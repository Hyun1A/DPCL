import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.bsc import BranchedClassifier
from models.resnet import build_model
from utils.data_loader import STATS, TestDataset, load_json

p = argparse.ArgumentParser()
p.add_argument('--exp', default='ed2')
p.add_argument('--dataset', default='cifar100')
p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
p.add_argument('--inits', type=int, nargs='+', default=[1])
p.add_argument('--root', default='.')
p.add_argument('--out', default='results/ed4/flat.json')
p.add_argument('--n_dir', type=int, default=10)
p.add_argument('--n_eval', type=int, default=2000)
p.add_argument('--hess_n', type=int, default=512)
p.add_argument('--hess_iter', type=int, default=20)
p.add_argument('--gpu', default='0')
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
dev = torch.device('cuda')
RHOS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
N_TASKS = 5
os.makedirs(os.path.dirname(a.out), exist_ok=True)
test = TestDataset(a.root, a.dataset, load_json(a.root, a.dataset, 'val'))
MEAN, STD, _ = STATS[a.dataset]


def load(mode, init, seed, task):
    d = os.path.join('results', a.exp, a.dataset, mode, 'memory_size_2000', f'init{init}_stream{seed}')
    ck = torch.load(os.path.join(d, f'ckpt_task{task}.pt'), map_location='cpu')
    net = build_model('resnet34', a.dataset)
    sd = ck['model']
    if mode == 'dpcl':
        n, C, D = sd['fc.weight'].shape
        net.fc = BranchedClassifier(D, C, n)
    else:
        net.fc = torch.nn.Linear(sd['fc.weight'].shape[1], sd['fc.weight'].shape[0])
    net.load_state_dict(sd)
    return net.eval().to(dev), ck['exposed_classes']


def logits(net, x):
    f = net.features(x)
    out = net.fc(f)
    if out.dim() == 3:
        return torch.log(F.softmax(out.float(), -1).mean(0).clamp(min=1e-12))
    return out.float()


def eval_set(exposed, classes, n, seed=0):
    idx_map = {c: i for i, c in enumerate(exposed)}
    idx = [i for i, k in enumerate(test.klass) if k in classes]
    rng = np.random.RandomState(seed)
    if len(idx) > n:
        idx = sorted(rng.choice(idx, n, replace=False).tolist())
    x = test.images[idx].float().div(255.)
    m = torch.tensor(MEAN).view(1, 3, 1, 1)
    s = torch.tensor(STD).view(1, 3, 1, 1)
    x = (x - m) / s
    y = torch.LongTensor([idx_map[test.klass[i]] for i in idx])
    return x, y


@torch.no_grad()
def loss_on(net, x, y, bs=500):
    tot = 0.0
    for i in range(0, len(x), bs):
        lg = logits(net, x[i:i + bs].to(dev))
        tot += F.cross_entropy(lg, y[i:i + bs].to(dev), reduction='sum').item()
    return tot / len(x)


def directions(net, part, g):
    ds = {}
    for name, p_ in net.named_parameters():
        is_fc = name.startswith('fc.')
        if (part == 'enc' and is_fc) or (part == 'cls' and not is_fc):
            continue
        d = torch.randn(p_.shape, generator=g, device=dev)
        if is_fc:
            d = d / d.norm() * p_.data.norm()
        elif p_.dim() > 1:
            dn = d.flatten(1).norm(dim=1).view(-1, *([1] * (p_.dim() - 1)))
            pn = p_.data.flatten(1).norm(dim=1).view(-1, *([1] * (p_.dim() - 1)))
            d = d / (dn + 1e-12) * pn
        else:
            d = torch.zeros_like(p_)
        ds[name] = d
    return ds


@torch.no_grad()
def perturb_curve(net, x, y, part):
    base = loss_on(net, x, y)
    g = torch.Generator(device=dev)
    g.manual_seed(0)
    orig = {n: p_.data.clone() for n, p_ in net.named_parameters()}
    out = {r: [] for r in RHOS[1:]}
    for _ in range(a.n_dir):
        ds = directions(net, part, g)
        for r in RHOS[1:]:
            for n, p_ in net.named_parameters():
                if n in ds:
                    p_.data.copy_(orig[n] + r * ds[n])
            out[r].append(loss_on(net, x, y) - base)
    for n, p_ in net.named_parameters():
        p_.data.copy_(orig[n])
    return base, {str(r): (float(np.mean(v)), float(np.std(v)), float(np.max(v))) for r, v in out.items()}


def top_eig(net, x, y, mb=128):
    params = [p_ for p_ in net.parameters() if p_.requires_grad]
    n = min(a.hess_n, len(x))
    g = torch.Generator()
    g.manual_seed(0)
    v = [torch.randn(p_.shape, generator=g).to(dev) for p_ in params]
    nrm = torch.sqrt(sum((vi ** 2).sum() for vi in v))
    v = [vi / nrm for vi in v]
    lam = 0.0
    for _ in range(a.hess_iter):
        hv = [torch.zeros_like(p_) for p_ in params]
        for i in range(0, n, mb):
            xb, yb = x[i:min(i + mb, n)].to(dev), y[i:min(i + mb, n)].to(dev)
            loss = F.cross_entropy(logits(net, xb), yb) * len(xb) / n
            grads = torch.autograd.grad(loss, params, create_graph=True)
            hb = torch.autograd.grad(grads, params, grad_outputs=v)
            hv = [h + hbi.detach() for h, hbi in zip(hv, hb)]
            del grads, hb, loss
        lam = float(sum((h * vi).sum() for h, vi in zip(hv, v)))
        nrm = torch.sqrt(sum((h ** 2).sum() for h in hv))
        v = [h / (nrm + 1e-12) for h in hv]
    return lam


res = []
for mode in ['er', 'dpcl']:
    for init in a.inits:
        for seed in a.seeds:
            for task in range(N_TASKS - 1):
                try:
                    net, exposed = load(mode, init, seed, task)
                    net_next, exposed_next = load(mode, init, seed, task + 1)
                except FileNotFoundError:
                    continue
                x, y = eval_set(exposed, set(exposed), a.n_eval, seed)
                r = {'mode': mode, 'init': init, 'seed': seed, 'task': task}
                for part in ['all', 'enc', 'cls']:
                    base, curve = perturb_curve(net, x, y, part)
                    r['loss'] = base
                    r[f'curve_{part}'] = curve
                r['top_eig'] = top_eig(net, x, y)

                xo, yo = eval_set(exposed_next, set(exposed), a.n_eval, seed)
                r['old_loss_before'] = loss_on(net, *eval_set(exposed, set(exposed), a.n_eval, seed))
                r['old_loss_after'] = loss_on(net_next, xo, yo)
                with torch.no_grad():
                    pa = logits(net_next, xo[:1000].to(dev)).argmax(-1).cpu()
                    pb = logits(net, x[:1000].to(dev)).argmax(-1).cpu()
                r['old_acc_before'] = float((pb == y[:1000]).float().mean())
                r['old_acc_after'] = float((pa == yo[:1000]).float().mean())
                res.append(r)
                print(mode, init, seed, task, 'eig %.2f' % r['top_eig'], 'cls0.2 %.3f' % r['curve_cls']['0.2'][0],
                      'old %.3f->%.3f' % (r['old_loss_before'], r['old_loss_after']), flush=True)
                json.dump(res, open(a.out, 'w'), indent=1)
