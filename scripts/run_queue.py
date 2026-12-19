import argparse
import os
import subprocess
import time


def count_on_gpu(g):
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return sum(1 for l in out.splitlines() if 'main.py' in l and f'--gpu_idx {g} ' in l + ' ' and 'python' in l)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('jobs')
    p.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    p.add_argument('--slots', type=int, default=4)
    p.add_argument('--global_cap', type=int, default=0)
    a = p.parse_args()

    jobs = [l.rstrip('\n').split(' ', 1) for l in open(a.jobs) if l.strip() and not l.startswith('#')]
    mine = {g: 0 for g in a.gpus}
    running = []
    env = dict(os.environ, PYTHONWARNINGS='ignore', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    while jobs or running:
        while jobs:
            cand = [g for g in a.gpus if mine[g] < a.slots]
            if a.global_cap > 0:
                cnt = {g: count_on_gpu(g) for g in cand}
                cand = sorted([g for g in cand if cnt[g] < a.global_cap], key=lambda g: cnt[g])
            if not cand:
                break
            g = cand[0]
            log, cmd = jobs.pop(0)
            os.makedirs(os.path.dirname(log) or '.', exist_ok=True)
            fp = open(log, 'w')
            proc = subprocess.Popen(cmd.replace('{gpu}', g), shell=True, stdout=fp, stderr=subprocess.STDOUT, env=env)
            running.append((proc, g, fp, log))
            mine[g] += 1
            print(time.strftime('%m-%d %H:%M:%S'), 'start', g, log, flush=True)
            if a.global_cap > 0:
                time.sleep(15)
        time.sleep(20)
        for r in list(running):
            if r[0].poll() is not None:
                running.remove(r)
                r[2].close()
                mine[r[1]] -= 1
                print(time.strftime('%m-%d %H:%M:%S'), 'done', r[1], r[0].returncode, r[3], flush=True)


if __name__ == '__main__':
    main()
