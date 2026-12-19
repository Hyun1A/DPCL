import csv
import glob
import json
import os

rows = []
for f in sorted(glob.glob('results/*/cifar100*/*/memory_size_2000/*/summary.json')):
    parts = f.split(os.sep)
    exp, ds, mode, run = parts[1], parts[2], parts[3], parts[5]
    d = json.load(open(f))
    init, stream = run.replace('init', '').split('_stream')
    rows.append({'exp': exp, 'dataset': ds, 'mode': mode, 'init': int(init), 'stream': int(stream),
                 'acc': 100 * d['A_last'], 'fm': 100 * d['FM'], 'auc': 100 * d['A_auc'],
                 'hours': d.get('train_time_sec', 0) / 3600})
os.makedirs('results/summ', exist_ok=True)
with open('results/summ/runs.csv', 'w', newline='') as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0]) if rows else ['exp'])
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r['exp'], r['mode'], r['init'], r['stream'], '%.2f %.2f' % (r['acc'], r['fm']))
