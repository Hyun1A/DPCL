import argparse
import csv
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--exps', nargs='+', default=['ed2'])
p.add_argument('--dataset', default='cifar100')
p.add_argument('--out', default='results/summ')
p.add_argument('--bin', type=int, default=250)
p.add_argument('--task_n', type=int, default=10000)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
PFI_COLS = ['layer', 'zeta', 's', 'mu_a', 'mu_m', 'h_norm', 'noise', 'noise_max', 'partner', 'partner_max', 'total',
            'total_max', 'same', 'partner_same', 'partner_diff', 'iter', 'n_samples']
summary = {}
for exp in a.exps:
    for f in sorted(glob.glob(os.path.join('results', exp, a.dataset, '*', 'memory_size_2000', '*', 'dyn.npz'))):
        parts = f.split(os.sep)
        mode, run = parts[-4], parts[-2]
        d = np.load(f)
        if 'step' not in d.files:
            continue
        step, meta = d['step'], d['step_meta']
        ns = meta[:, 1]
        nb = int(np.ceil(ns.max() / a.bin))
        rows = []
        pfi = d['pfi'] if 'pfi' in d.files else None
        if pfi is not None:
            P = {c: pfi[:, i] for i, c in enumerate(PFI_COLS)}
            pns = P['n_samples']
        win = d['win'] if 'win' in d.files else None
        for b in range(nb):
            lo, hi = b * a.bin, (b + 1) * a.bin
            m = (ns > lo) & (ns <= hi)
            if not m.any():
                continue
            r = {'n_samples': hi, 'task': int((hi - 1) // a.task_n), 'drift_mean': float(step[m, 0].mean()),
                 'drift_max': float(step[m, 0].max()), 'phi_norm': float(step[m, 1].mean()), 'lr': float(meta[m, 3].mean()),
                 'n_cls': int(meta[m, 2].max())}
            if win is not None:
                mw = (win[:, 1] > lo) & (win[:, 1] <= hi)
                for j, c in [(3, 'drift100'), (4, 'drift1000'), (6, 'swag_test'), (7, 'swag_pima')]:
                    v = win[mw, j]
                    v = v[np.isfinite(v)]
                    r[c] = float(v.mean()) if v.size else np.nan
            if pfi is not None:
                mp = (pns > lo) & (pns <= hi)
                for L in (0, 1, 2):
                    ml = mp & (P['layer'] == L)
                    if not ml.any():
                        continue
                    hn = P['h_norm'][ml]
                    r[f'L{L}_noise_rel'] = float((P['noise'][ml] / hn).mean())
                    r[f'L{L}_partner_rel'] = float((P['partner'][ml] / hn).mean())
                    r[f'L{L}_partner_max_rel'] = float((P['partner_max'][ml] / hn).max())
                    r[f'L{L}_total_rel'] = float((P['total'][ml] / hn).mean())
                    r[f'L{L}_partner_same_rel'] = float((P['partner_same'][ml] / hn).mean())
                    r[f'L{L}_partner_diff_rel'] = float((P['partner_diff'][ml] / hn).mean())
                r['pfi_same'] = float(P['same'][mp].mean()) if mp.any() else np.nan
                r['pfi_s'] = float(P['s'][mp].mean()) if mp.any() else np.nan
            rows.append(r)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'n_samples', k))
        with open(os.path.join(a.out, f'{exp}_{mode}_{run}_dyn.csv'), 'w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        s = {'drift_step_mean': float(step[1:, 0].mean()), 'drift_step_p95': float(np.percentile(step[1:, 0], 95)),
             'drift_step_max': float(step[1:, 0].max()), 'phi_norm_end': float(step[-1, 1])}
        bnd = [i for i in range(1, len(ns)) if (ns[i] - 1) // a.task_n != (ns[i - 1] - 1) // a.task_n]
        s['drift_step_at_boundary_max'] = float(max(step[i:i + 300, 0].max() for i in bnd)) if bnd else np.nan
        if win is not None:
            for j, c in [(3, 'drift100'), (4, 'drift1000'), (6, 'swag_test'), (7, 'swag_pima')]:
                v = win[:, j]
                v = v[np.isfinite(v)]
                if v.size:
                    s[c + '_mean'], s[c + '_max'] = float(v.mean()), float(v.max())
        if pfi is not None:
            for L in (0, 1, 2):
                ml = P['layer'] == L
                if ml.any():
                    hn = P['h_norm'][ml]
                    s[f'L{L}_noise_rel_mean'] = float((P['noise'][ml] / hn).mean())
                    s[f'L{L}_noise_rel_max'] = float((P['noise_max'][ml] / hn).max())
                    s[f'L{L}_partner_rel_mean'] = float((P['partner'][ml] / hn).mean())
                    s[f'L{L}_partner_rel_max'] = float((P['partner_max'][ml] / hn).max())
                    s[f'L{L}_total_rel_mean'] = float((P['total'][ml] / hn).mean())
                    s[f'L{L}_total_rel_max'] = float((P['total_max'][ml] / hn).max())
                    s[f'L{L}_partner_same_rel_mean'] = float((P['partner_same'][ml] / hn)[P['same'][ml] > 0].mean()) \
                        if (P['same'][ml] > 0).any() else np.nan
                    s[f'L{L}_partner_diff_rel_mean'] = float((P['partner_diff'][ml] / hn).mean())
            s['pfi_same_frac'] = float(P['same'].mean())
        summary[f'{exp}/{mode}/{run}'] = s
json.dump(summary, open(os.path.join(a.out, 'dyn_summary.json'), 'w'), indent=1)
print(len(summary), 'runs')
