import argparse
import glob
import json
import os
from multiprocessing import Pool

import pyarrow.parquet as pq

OUT = None
WNIDS = None


def work(path):
    split = 'train' if os.path.basename(path).startswith('train') else 'val'
    shard = os.path.basename(path).split('-')[1]
    pf = pq.ParquetFile(path)
    n = 0
    row = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=['label'])
        labels = t.column('label').to_pylist()
        keep = [i for i, l in enumerate(labels) if 0 <= l < 100]
        if keep:
            imgs = pf.read_row_group(rg, columns=['image']).column('image').to_pylist()
            for i in keep:
                w = WNIDS[labels[i]]
                b = imgs[i]['bytes']
                ext = 'JPEG' if b[:2] == b'\xff\xd8' else 'PNG'
                fn = os.path.join(OUT, split, w, f'{w}_{split}_{shard}_{row + i:06d}.{ext}')
                with open(fn, 'wb') as fp:
                    fp.write(b)
                n += 1
        row += len(labels)
    return path, n


def main():
    global OUT, WNIDS
    p = argparse.ArgumentParser()
    p.add_argument('--raw', required=True)
    p.add_argument('--wnids', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()
    WNIDS = [l.strip() for l in open(a.wnids) if l.strip()]
    assert len(WNIDS) == 100 and WNIDS == sorted(WNIDS)
    OUT = os.path.join(a.out, 'imagenet100', 'data')
    for s in ['train', 'val']:
        for w in WNIDS:
            os.makedirs(os.path.join(OUT, s, w), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.raw, 'train-*.parquet')) + glob.glob(os.path.join(a.raw, 'val-*.parquet')))
    tot = 0
    with Pool(a.workers) as pool:
        for path, n in pool.imap_unordered(work, files):
            tot += n
            print(os.path.basename(path), n, flush=True)
    print('total', tot)
    with open(os.path.join(a.out, 'imagenet100', 'meta.json'), 'w') as fp:
        json.dump({'classes': WNIDS}, fp, indent=1)


if __name__ == '__main__':
    main()
