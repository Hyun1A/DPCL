import argparse

p = argparse.ArgumentParser()
p.add_argument('--exp_name', default='final')
p.add_argument('--modes', nargs='+', default=['er', 'dpcl'])
p.add_argument('--datasets', nargs='+', default=['cifar100', 'cifar100_sc', 'imagenet100'])
p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
a = p.parse_args()
for d in a.datasets:
    for m in a.modes:
        for s in a.seeds:
            print(f'results/logs/{a.exp_name}_{d}_{m}_s{s}.out ./scripts/run.sh {a.exp_name} {m} {d} {s} {{gpu}}')
