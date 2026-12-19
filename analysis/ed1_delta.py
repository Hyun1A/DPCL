import argparse
import json
import time
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.resnet import build_model
from models.bsc import BranchedClassifier
from utils.data_loader import STATS, load_json, load_uint8

p = argparse.ArgumentParser()
p.add_argument('--dataset', default='cifar100')
p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
p.add_argument('--root', default='.')
p.add_argument('--ckpt_exp', default='')
p.add_argument('--ckpt_root', default='results')
p.add_argument('--out', default='results/ed1')
p.add_argument('--anchors_per_task', type=int, default=400)
p.add_argument('--win', type=int, default=1000)
p.add_argument('--k', type=int, default=100)
p.add_argument('--past_subset', type=int, default=0)
p.add_argument('--gpu', default='0')
p.add_argument('--only_ckpt', type=int, default=0)
p.add_argument('--ckpt_seeds', type=int, nargs='+', default=None)
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
dev = torch.device('cuda')
torch.backends.cudnn.benchmark = True

DS = a.dataset
N_TASKS = 10 if DS == 'imagenet100' else 5
MEAN, STD, SIZE = STATS[DS]
SIG = {'cifar100': (0.2, 0.1, [0, 1]), 'cifar100_sc': (0.2, 0.1, [0, 1]), 'imagenet100': (0.4, 0.2, [0, 1, 2])}[DS]
RADII = np.round(np.concatenate([np.arange(0.02, 1.0, 0.02), np.arange(1.0, 1.81, 0.05)]), 3)
os.makedirs(a.out, exist_ok=True)

_img_cache = {}


def images(files):
    out = []
    for f in files:
        if f in _img_cache:
            out.append(_img_cache[f])
            continue
        im = load_uint8(a.root, DS, f)
        if DS != 'imagenet100':
            _img_cache[f] = im
        out.append(im)
    x = torch.stack(out).to(dev).float().div_(255.)
    m = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return (x - m) / s


def stream_for_seed(seed, mode=None):
    if a.ckpt_exp and mode:
        d = os.path.join(a.ckpt_root, a.ckpt_exp, DS, mode, 'memory_size_2000', f'init1_stream{seed}')
        so = os.path.join(d, 'stream_order.json')
        if os.path.exists(so):
            order = json.load(open(so))
            lab = {}
            for t in range(N_TASKS):
                for r in load_json(a.root, DS, 'train', N_TASKS, seed, t):
                    lab[r['file_name']] = r['klass']
            return [[(f, lab[f]) for f in task] for task in order]
    rng = random.Random(seed)
    out = []
    for t in range(N_TASKS):
        s = load_json(a.root, DS, 'train', N_TASKS, seed, t)
        rng.shuffle(s)
        out.append([(r['file_name'], r['klass']) for r in s])
    return out


class Space:

    def __init__(self, name, net=None, layer=None, head=None):
        self.name, self.net, self.layer, self.head = name, net, layer, head

    @torch.no_grad()
    def __call__(self, x):
        if self.net is None:
            return x.flatten(1)
        h = self.net.stem(x)
        for i, st in enumerate(self.net.stages):
            h = st(h)
            if self.layer == i + 1:
                return h.flatten(1)
        return self.net.pool(h).flatten(1)

    @torch.no_grad()
    def logits(self, x):
        f = self.net.features(x)
        w = self.head
        if isinstance(w, BranchedClassifier):
            return torch.log(F.softmax(w(f).float(), -1).mean(0).clamp(min=1e-12))
        return w(f).float()


def load_ckpt(mode, seed, task):
    d = os.path.join(a.ckpt_root, a.ckpt_exp, DS, mode, 'memory_size_2000', f'init1_stream{seed}')
    ck = torch.load(os.path.join(d, f'ckpt_task{task}.pt'), map_location='cpu')
    net = build_model('resnet34', DS)
    sd = ck['model']
    if mode == 'dpcl':
        n_heads, C, D = sd['fc.weight'].shape
        net.fc = BranchedClassifier(D, C, n_heads)
    else:
        net.fc = torch.nn.Linear(sd['fc.weight'].shape[1], sd['fc.weight'].shape[0])
    net.load_state_dict(sd)
    net.eval().to(dev)
    return net, ck['exposed_classes']


def feats(space, files, bs=256):
    out = []
    for i in range(0, len(files), bs):
        out.append(space(images(files[i:i + bs])).half())
    return torch.cat(out)


def pdist(A, B):
    a2 = (A.float() ** 2).sum(1, keepdim=True)
    b2 = (B.float() ** 2).sum(1, keepdim=True).T
    return (a2 + b2 - 2 * A.float() @ B.float().T).clamp(min=0).sqrt()


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    return {'n': int(v.size), 'mean': float(v.mean()), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)),
            'max': float(v.max()), 'min': float(v.min())}


@torch.no_grad()
def pfi_mc(space, flat_files, labels, n=4000, seed=0):
    g = np.random.RandomState(seed)
    sa, sm, _ = SIG
    res = {}
    idx = g.choice(len(flat_files), size=min(n, len(flat_files)), replace=False)
    files = [flat_files[i] for i in idx]
    cmap = {c: j for j, c in enumerate(dict.fromkeys(labels))}
    lab = np.asarray([cmap[labels[i]] for i in idx], dtype=np.int64)
    for s_name, s_val in [('new_class', 1.0), ('loss1', float(np.arctan(1.0))), ('loss0.3', float(np.arctan(0.3)))]:
        nz, mix, rel_nz, rel_mix, same = [], [], [], [], []
        for i in range(0, len(files), 128):
            x = images(files[i:i + 128])
            h = space_raw(space, x)
            B = h.shape[0]
            perm = torch.randperm(B, device=dev)
            zeta = float(g.beta(1, 1))
            mu_m = sm * s_val * float(g.beta(2, 5))
            mu_a = sa * s_val * float(g.beta(2, 5))
            hn = (1 + mu_m * (2 * torch.rand_like(h) - 1)) * h + mu_a * torch.randn_like(h)
            out = zeta * hn + (1 - zeta) * hn[perm]
            n0 = h.flatten(1).norm(dim=1)
            d_nz = (hn - h).flatten(1).norm(dim=1)
            d_mix = (out - h).flatten(1).norm(dim=1)
            nz += d_nz.tolist(); mix += d_mix.tolist()
            rel_nz += (d_nz / n0).tolist(); rel_mix += (d_mix / n0).tolist()
            ll = torch.as_tensor(lab[i:i + B], device=dev)
            same += (ll == ll[perm]).float().tolist()
        res[s_name] = {'noise': stats(nz), 'noise_mix': stats(mix), 'noise_rel_norm': stats(rel_nz),
                       'noise_mix_rel_norm': stats(rel_mix), 'partner_same_label': float(np.mean(same))}
    xs = images(files[:2000])
    hs = torch.cat([space_raw(space, xs[i:i + 250]).flatten(1).float() for i in range(0, len(xs), 250)])
    h = len(hs) // 2
    sc = float(torch.median((hs[:h] - hs[h:2 * h]).norm(dim=1)))
    for s_name in res:
        res[s_name]['scale'] = sc
        res[s_name]['noise_rel'] = {k: (v / sc if k not in ('n',) else v) for k, v in res[s_name]['noise'].items()}
        res[s_name]['noise_mix_rel'] = {k: (v / sc if k not in ('n',) else v) for k, v in res[s_name]['noise_mix'].items()}
    return res


@torch.no_grad()
def space_raw(space, x):
    if space.net is None:
        return x
    h = space.net.stem(x)
    for i, st in enumerate(space.net.stages):
        h = st(h)
        if space.layer == i + 1:
            return h
    return space.net.pool(h).flatten(1)


@torch.no_grad()
def analyse(space, stream, seed, tag, ckpt_fn=None):
    rng = np.random.RandomState(1000 + seed)
    flat = [f for task in stream for f, _ in task]
    klass = [c for task in stream for _, c in task]
    cls_id = {c: i for i, c in enumerate(dict.fromkeys(klass))}
    y = np.asarray([cls_id[c] for c in klass])
    task_of = np.concatenate([[t] * len(task) for t, task in enumerate(stream)])
    starts = np.cumsum([0] + [len(t) for t in stream])
    Nall = len(flat)
    rec = {k: [] for k in ['task', 'pos', 'norm', 'scale', 'next', 'next_same', 'next_same_gap', 'nn_k', 'nn_k_same', 'nn_k_samelab',
                           'eta1_past_max', 'mem_mean', 'mem_max', 'mem_nn_same', 'mem_nn_diff', 'boundary_nn',
                           'loss_anchor', 'loss_max_ball_nnk', 'loss_max_ball_next', 'inball_same_frac_nnk']}
    curve_in = np.zeros(len(RADII))
    curve_same = np.zeros(len(RADII))
    curve_cov = np.zeros(len(RADII))
    n_curve = 0
    full = None
    dim = space(images(flat[:2])).shape[1]
    if Nall * dim * 2 < 2.5e9 and DS != 'imagenet100':
        full = feats(space, flat)
    past_sub = a.past_subset if (a.past_subset or full is not None) else 3000
    t_start = time.time()
    print(f'  [{tag} s{seed}] full feats: {full is not None}', flush=True)
    for t in range(N_TASKS):
        print(f'  [{tag} s{seed}] task {t} t={time.time() - t_start:.0f}s', flush=True)
        lo, hi = starts[t], starts[t + 1]
        anchors = np.sort(rng.choice(np.arange(lo, hi), size=min(a.anchors_per_task, hi - lo), replace=False))
        if ckpt_fn is not None:
            space = ckpt_fn(t)
            full = feats(space, flat) if full is not None else None
            torch.cuda.empty_cache()
        if True:
            ridx = rng.choice(np.arange(0, hi), size=min(2000, hi), replace=False)
            Fr = full[torch.as_tensor(ridx, device=dev)] if full is not None else feats(space, [flat[i] for i in ridx])
            h = len(ridx) // 2
            scale = float(torch.median((Fr[:h].float() - Fr[h:2 * h].float()).norm(dim=1)))
            del Fr
        CH = 10 if DS == 'imagenet100' else 50
        for s0 in range(0, len(anchors), CH):
            A = anchors[s0:s0 + CH]
            if past_sub:
                past_pool = rng.choice(np.arange(0, max(A.max(), 1)), size=min(past_sub, max(A.max(), 1)), replace=False)
            else:
                past_pool = np.arange(0, A.max())
            nb = np.arange(starts[t + 1], min(starts[t + 1] + (300 if DS == 'imagenet100' else 1000), Nall))                 if t + 1 < N_TASKS else np.array([], dtype=int)
            if full is not None:
                Fm, pos = full, None
            else:
                need = set(A.tolist())
                for i in A:
                    need.update(range(i + 1, min(i + 1 + a.win, Nall)))
                need.update(past_pool.tolist())
                need.update(nb.tolist())
                need = np.asarray(sorted(need))
                Fm = feats(space, [flat[i] for i in need])
                pos = {int(v): j for j, v in enumerate(need)}

            def ix(arr):
                arr = np.asarray(arr, dtype=np.int64).ravel()
                if pos is not None:
                    arr = np.asarray([pos[int(v)] for v in arr], dtype=np.int64)
                return torch.as_tensor(arr, device=dev)
            FA = Fm[ix(A)]
            nA = FA.float().norm(dim=1)
            for j, i in enumerate(A):
                i = int(i)
                rec['task'].append(t); rec['pos'].append(i); rec['norm'].append(float(nA[j])); rec['scale'].append(scale)
                fa = FA[j:j + 1]
                w = np.arange(i + 1, min(i + 1 + a.win, Nall))
                if len(w) == 0:
                    for k in list(rec)[5:]:
                        rec[k].append(np.nan)
                    continue
                dw = pdist(fa, Fm[ix(w)])[0].cpu().numpy()
                rec['next'].append(float(dw[0]))
                same = np.flatnonzero(y[w] == y[i])
                rec['next_same'].append(float(dw[same[0]]) if same.size else np.nan)
                rec['next_same_gap'].append(int(same[0] + 1) if same.size else np.nan)
                kk = min(a.k, len(w))
                jn = int(np.argmin(dw[:kk]))
                rec['nn_k'].append(float(dw[jn]))
                rec['nn_k_same'].append(float(y[w[jn]] == y[i]))
                sk = same[same < kk]
                rec['nn_k_samelab'].append(float(dw[sk].min()) if sk.size else np.nan)
                if sk.size:
                    r = dw[sk].min()
                    inball = dw[:kk] <= r + 1e-6
                    rec['inball_same_frac_nnk'].append(float((y[w[:kk]][inball] == y[i]).mean()))
                else:
                    rec['inball_same_frac_nnk'].append(np.nan)
                pp = past_pool[past_pool < i]
                if pp.size:
                    dp = pdist(fa, Fm[ix(pp)])[0].cpu().numpy()
                    rec['eta1_past_max'].append(float(max(dp.max(), dw[0])))
                    mem = pp if pp.size <= 2000 else rng.choice(pp, 2000, replace=False)
                    dm = pdist(fa, Fm[ix(mem)])[0].cpu().numpy()
                    rec['mem_mean'].append(float(dm.mean())); rec['mem_max'].append(float(dm.max()))
                    ms = y[mem] == y[i]
                    rec['mem_nn_same'].append(float(dm[ms].min()) if ms.any() else np.nan)
                    rec['mem_nn_diff'].append(float(dm[~ms].min()) if (~ms).any() else np.nan)
                else:
                    for k in ['eta1_past_max', 'mem_mean', 'mem_max', 'mem_nn_same', 'mem_nn_diff']:
                        rec[k].append(np.nan)
                if nb.size and i >= starts[t + 1] - 200:
                    db = pdist(fa, Fm[ix(nb)])[0].cpu().numpy()
                    rec['boundary_nn'].append(float(db.min()))
                else:
                    rec['boundary_nn'].append(np.nan)

                rel = dw / max(scale, 1e-8)
                sl = (y[w] == y[i])
                for ri, r in enumerate(RADII):
                    m = rel <= r
                    curve_in[ri] += m.sum(); curve_same[ri] += (m & sl).sum(); curve_cov[ri] += float(m.any())
                n_curve += 1

                if space.head is not None and sk.size:
                    r = dw[sk].min()
                    ball = w[:kk][dw[:kk] <= r + 1e-6]
                    xs = images([flat[i]] + [flat[v] for v in ball])
                    lg = space.logits(xs)
                    lab_i = space.cls_index.get(klass[i], None)
                    if lab_i is not None:
                        ce = F.cross_entropy(lg, torch.full((lg.shape[0],), lab_i, device=dev), reduction='none').cpu().numpy()
                        rec['loss_anchor'].append(float(ce[0])); rec['loss_max_ball_nnk'].append(float(ce.max()))
                        r2 = dw[0]
                        ball2 = w[:kk][dw[:kk] <= r2 + 1e-6]
                        xs2 = images([flat[i]] + [flat[v] for v in ball2])
                        ce2 = F.cross_entropy(space.logits(xs2), torch.full((len(ball2) + 1,), lab_i, device=dev),
                                              reduction='none').cpu().numpy()
                        rec['loss_max_ball_next'].append(float(ce2.max()))
                    else:
                        for k in ['loss_anchor', 'loss_max_ball_nnk', 'loss_max_ball_next']:
                            rec[k].append(np.nan)
                else:
                    for k in ['loss_anchor', 'loss_max_ball_nnk', 'loss_max_ball_next']:
                        rec[k].append(np.nan)
    n = np.asarray(rec['scale'])
    summ = {'scale': stats(rec['scale']), 'norm': stats(rec['norm'])}
    for k in rec:
        if k in ('task', 'pos', 'norm', 'scale', 'nn_k_same', 'next_same_gap', 'inball_same_frac_nnk') or k.startswith('loss'):
            summ[k] = stats(rec[k])
            continue
        summ[k] = stats(rec[k])
        summ[k + '_rel'] = stats(np.asarray(rec[k]) / n)
    summ['past_subset'] = int(past_sub)
    summ['nn_k_same_frac'] = float(np.nanmean(rec['nn_k_same']))
    summ['next_same_label_frac'] = float(np.mean([y[i + 1] == y[i] for i in rec['pos'] if i + 1 < Nall]))
    summ['curve'] = {'radii_rel': RADII.tolist(), 'same_frac': (curve_same / np.maximum(curve_in, 1)).tolist(),
                     'coverage': (curve_cov / max(n_curve, 1)).tolist(), 'mean_count': (curve_in / max(n_curve, 1)).tolist()}
    np.savez_compressed(os.path.join(a.out, f'{DS}_{tag}_s{seed}.npz'), **{k: np.asarray(v, dtype=np.float64) for k, v in rec.items()})
    return summ


def random_net(seed):
    torch.manual_seed(seed)
    net = build_model('resnet34', DS)
    return net.eval().to(dev)


def main():
    sp = os.path.join(a.out, f'{DS}_summary.json')
    allres = json.load(open(sp)) if (a.only_ckpt and os.path.exists(sp)) else {}
    for seed in a.seeds:
        res = allres.get(str(seed), {})
        stream = stream_for_seed(seed)
        flat = [f for task in stream for f, _ in task]
        klass = [c for task in stream for _, c in task]
        if a.only_ckpt:
            run_ckpt(seed, res)
            allres[str(seed)] = res
            json.dump(allres, open(sp, 'w'), indent=1)
            print('seed', seed, 'ckpt done', flush=True)
            continue
        res['input'] = analyse(Space('input'), stream, seed, 'input')
        res['input_pfi'] = pfi_mc(Space('input'), flat, klass, seed=seed)
        rn = random_net(seed)
        for L in SIG[2][1:]:
            sp = Space(f'rand_stage{L}', rn, L)
            res[f'rand_stage{L}'] = analyse(sp, stream, seed, f'rand_stage{L}')
            res[f'rand_stage{L}_pfi'] = pfi_mc(sp, flat, klass, seed=seed)
        res['rand_penult'] = analyse(Space('rand_penult', rn, None), stream, seed, 'rand_penult')
        if a.ckpt_exp:
            run_ckpt(seed, res)
        allres[str(seed)] = res
        json.dump(allres, open(os.path.join(a.out, f'{DS}_summary.json'), 'w'), indent=1)
        print('seed', seed, 'done', flush=True)
        _img_cache.clear()


def run_ckpt(seed, res):
    if True:
        if True:
            for mode in ['er', 'dpcl']:
                st_m = stream_for_seed(seed, mode)
                for L in SIG[2][1:] + [None]:
                    def ckpt_fn(t, mode=mode, L=L):
                        net, exposed = load_ckpt(mode, seed, t)
                        sp = Space(f'{mode}_{L}', net, L, head=net.fc)
                        sp.cls_index = {c: i for i, c in enumerate(exposed)}
                        return sp
                    tag = f'{mode}_stage{L}' if L is not None else f'{mode}_penult'
                    res[tag] = analyse(ckpt_fn(0), st_m, seed, tag, ckpt_fn=ckpt_fn)
                    if L is not None:
                        net, exposed = load_ckpt(mode, seed, N_TASKS - 1)
                        res[tag + '_pfi'] = pfi_mc(Space(tag, net, L), [f for tk in st_m for f, _ in tk],
                                                   [c for tk in st_m for _, c in tk], seed=seed)


if __name__ == '__main__':
    main()
