import argparse
import glob
import json
import os

import numpy as np

PAPER = {
    ('cifar100', 'er'): (36.87, 1.53, 44.98, 0.91), ('cifar100', 'dpcl'): (45.27, 1.32, 37.66, 1.18),
    ('cifar100_sc', 'er'): (40.09, 0.62, 30.30, 0.60), ('cifar100_sc', 'dpcl'): (45.39, 1.34, 26.57, 1.63),
    ('imagenet100', 'er'): (22.35, 0.29, 51.87, 0.24), ('imagenet100', 'dpcl'): (30.92, 1.17, 37.33, 1.53),
}
NAMES = {'cifar100': 'CIFAR100', 'cifar100_sc': 'CIFAR100-SC', 'imagenet100': 'ImageNet-100'}


def load(log_root, exp, dataset, mode):
    runs = []
    for d in sorted(glob.glob(os.path.join(log_root, exp, dataset, mode, 'memory_size_*', 'seed_*'))):
        f = os.path.join(d, 'summary.json')
        if os.path.exists(f):
            s = json.load(open(f))
            s['anytime'] = json.load(open(os.path.join(d, 'anytime.json')))
            runs.append(s)
    return runs


def pm(x):
    return f'{np.mean(x):.2f}±{np.std(x):.2f}' if len(x) else '-'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log_root', default='results')
    p.add_argument('--exp', required=True)
    p.add_argument('--datasets', nargs='+', default=['cifar100', 'cifar100_sc', 'imagenet100'])
    p.add_argument('--modes', nargs='+', default=['er', 'dpcl'])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {(d, m): load(a.log_root, a.exp, d, m) for d in a.datasets for m in a.modes}

    lines = ['| Method | ' + ' | '.join(f'{NAMES[d]} ACC | {NAMES[d]} FM' for d in a.datasets) + ' |',
             '|---|' + '---|---|' * len(a.datasets)]
    for m in a.modes:
        prow, row = [f'{m.upper()} (paper)'], [f'{m.upper()} (ours)']
        for d in a.datasets:
            pa = PAPER[(d, m)]
            prow += [f'{pa[0]:.2f}±{pa[1]:.2f}', f'{pa[2]:.2f}±{pa[3]:.2f}']
            runs = res[(d, m)]
            row += [pm([100 * r['A_last'] for r in runs]) + f' (n={len(runs)})', pm([100 * r['FM'] for r in runs])]
        lines += ['| ' + ' | '.join(prow) + ' |', '| ' + ' | '.join(row) + ' |']
    md = '\n'.join(lines)
    open(os.path.join(a.out, 'table1.md'), 'w').write(md + '\n')
    print(md)

    curves = {}
    for (d, m), runs in res.items():
        if not runs:
            continue
        xs = [e['n_samples'] for e in runs[0]['anytime']]
        accs = np.array([[100 * e['acc'] for e in r['anytime']] for r in runs if len(r['anytime']) == len(xs)])
        curves[f'{d}/{m}'] = {'n_samples': xs, 'mean': accs.mean(0).tolist(), 'std': accs.std(0).tolist(),
                              'task_end': [e['n_samples'] for e in runs[0]['anytime'] if e['end_task']],
                              'n_seeds': len(accs)}
    json.dump(curves, open(os.path.join(a.out, 'anytime_curves.json'), 'w'))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(a.datasets), figsize=(5.2 * len(a.datasets), 3.6))
    axes = np.atleast_1d(axes)
    colors = {'er': '#7f7f7f', 'dpcl': '#d62728'}
    for ax, d in zip(axes, a.datasets):
        for m in a.modes:
            c = curves.get(f'{d}/{m}')
            if c is None:
                continue
            x, mu, sd = np.array(c['n_samples']), np.array(c['mean']), np.array(c['std'])
            ax.plot(x, mu, color=colors.get(m), label=f'{m.upper()} (n={c["n_seeds"]})', lw=1.8)
            ax.fill_between(x, mu - sd, mu + sd, color=colors.get(m), alpha=0.2, lw=0)
            for b in c['task_end']:
                ax.axvline(b, color='green', ls=':', lw=0.8)
            ax.set_xticks(c['task_end'])
            ax.set_xticklabels([f'T{i + 1}' for i in range(len(c['task_end']))])
        ax.set_title(NAMES[d])
        ax.set_xlabel('Task Boundary')
        ax.grid(axis='y', ls='--', alpha=0.5)
        ax.legend(loc='upper right', fontsize=8)
    axes[0].set_ylabel('Accuracy (%)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'figure3_anytime.png'), dpi=150)


if __name__ == '__main__':
    main()
