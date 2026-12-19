import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--final_root', default='results/final')
p.add_argument('--an_root', default='results/ed2')
p.add_argument('--out', default='results/ed4/boundary.json')
p.add_argument('--window', type=float, default=0.2)
a = p.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
TASK_N = {'cifar100': 10000, 'cifar100_sc': 10000, 'imagenet100': None}


def drops_overall(rec, n_tasks):
    ends = [r for r in rec if r['end_task']]
    out = []
    for tau in range(1, len(ends)):
        pre = ends[tau - 1]
        lo, hi = pre['n_samples'], ends[tau]['n_samples']
        win = [r for r in rec if lo < r['n_samples'] <= lo + a.window * (hi - lo)]
        if not win:
            continue
        mn = min(win, key=lambda r: r['acc'])
        out.append({'task': tau, 'pre': pre['acc'], 'min_after': mn['acc'], 'drop': pre['acc'] - mn['acc'],
                    'end': ends[tau]['acc'], 'recovery_samples': mn['n_samples'] - lo})
    return out


def drops_old(rec_cls, rec):
    ends = [i for i, r in enumerate(rec) if r['end_task']]
    out = []
    for tau in range(1, len(ends)):
        i0 = ends[tau - 1]
        n_old = len(rec_cls[i0]['exposed'])
        pre = float(np.mean(rec_cls[i0]['cls_acc'][:n_old]))
        lo, hi = rec[i0]['n_samples'], rec[ends[tau]]['n_samples']
        traj = [(rec_cls[i]['n_samples'], float(np.mean(rec_cls[i]['cls_acc'][:n_old])))
                for i in range(i0 + 1, ends[tau] + 1)]
        win = [v for v in traj if v[0] <= lo + a.window * (hi - lo)]
        if not win:
            continue
        mn = min(win, key=lambda v: v[1])
        out.append({'task': tau, 'pre_old': pre, 'min_old_after': mn[1], 'drop_old': pre - mn[1],
                    'end_old': traj[-1][1], 'traj': traj})
    return out


res = {'overall': {}, 'old': {}}
for ds in ['cifar100', 'cifar100_sc', 'imagenet100']:
    for mode in ['er', 'dpcl']:
        rows = []
        for f in sorted(glob.glob(os.path.join(a.final_root, ds, mode, 'memory_size_2000', 'seed_*', 'anytime.json'))):
            rows.append({'seed': f.split('seed_')[1].split('/')[0], 'drops': drops_overall(json.load(open(f)), 0)})
        res['overall'][f'{ds}/{mode}'] = rows
for f in sorted(glob.glob(os.path.join(a.an_root, '*', '*', 'memory_size_2000', '*', 'anytime_cls.json'))):
    parts = f.split(os.sep)
    key = f'{parts[-5]}/{parts[-4]}/{parts[-2]}'
    rec = json.load(open(os.path.join(os.path.dirname(f), 'anytime.json')))
    res['old'][key] = drops_old(json.load(open(f)), rec)


def agg(rows, k):
    per_seed = [np.mean([d[k] for d in r['drops']]) for r in rows if r['drops']]
    allv = [d[k] for r in rows for d in r['drops']]
    return {'mean_over_seeds': float(np.mean(per_seed)), 'std_over_seeds': float(np.std(per_seed)),
            'worst_boundary': float(np.max(allv)), 'n_seeds': len(per_seed)}


res['summary_overall'] = {key: agg(rows, 'drop') for key, rows in res['overall'].items() if rows}
old_sum = {}
for key, drops in res['old'].items():
    ds, mode, run = key.split('/')
    old_sum.setdefault(f'{ds}/{mode}', []).append({'drops': drops})
res['summary_old'] = {k: agg(v, 'drop_old') for k, v in old_sum.items()}
json.dump(res, open(a.out, 'w'), indent=1)
for k, v in res['summary_overall'].items():
    print('overall', k, v)
for k, v in res['summary_old'].items():
    print('old', k, v)
