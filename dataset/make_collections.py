import argparse
import json
import os

import numpy as np


def list_split(data_root, split, classes):
    recs = []
    for li, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(data_root, split, c))):
            recs.append({'klass': c, 'file_name': f'{split}/{c}/{f}', 'label': li})
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=['cifar100', 'cifar100_sc', 'imagenet100'])
    p.add_argument('--datasets_root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--n_tasks', type=int, default=None)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    a = p.parse_args()

    raw = 'cifar100' if 'cifar100' in a.dataset else 'imagenet100'
    meta = json.load(open(os.path.join(a.datasets_root, raw, 'meta.json')))
    classes = meta['classes']
    test_split = 'test' if raw == 'cifar100' else 'val'
    n_tasks = a.n_tasks or (10 if raw == 'imagenet100' else 5)
    data_root = os.path.join(a.datasets_root, raw, 'data')

    out = os.path.join(a.out, a.dataset)
    os.makedirs(out, exist_ok=True)
    train = list_split(data_root, 'train', classes)
    test = list_split(data_root, test_split, classes)
    json.dump(test, open(os.path.join(out, f'{a.dataset}_val.json'), 'w'))

    by_cls = {c: [r for r in train if r['klass'] == c] for c in classes}
    for seed in a.seeds:
        rng = np.random.RandomState(seed)
        if a.dataset == 'cifar100_sc':
            sup = meta['superclasses']
            order = rng.permutation(len(sup))
            per = len(sup) // n_tasks
            task_cls = [[c for c in classes if meta['fine2coarse'][c] in {sup[s] for s in order[t * per:(t + 1) * per]}]
                        for t in range(n_tasks)]
        else:
            order = rng.permutation(len(classes))
            per = len(classes) // n_tasks
            task_cls = [[classes[i] for i in order[t * per:(t + 1) * per]] for t in range(n_tasks)]
        for t, tc in enumerate(task_cls):
            recs = [r for c in tc for r in by_cls[c]]
            idx = rng.permutation(len(recs))
            recs = [recs[i] for i in idx]
            fn = os.path.join(out, f'{a.dataset}_split{n_tasks}_n100_m0_rand{seed}_task{t}.json')
            json.dump(recs, open(fn, 'w'))
            print(fn, len(tc), len(recs))


if __name__ == '__main__':
    main()
