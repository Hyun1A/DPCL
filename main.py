import json
import logging
import os
import random
import sys
from time import time

import numpy as np

from configuration.config import base_parser

args = base_parser()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_idx

import torch
from torchvision import transforms

from methods.dpcl import DPCL
from methods.er_baseline import ER
from utils.data_loader import STATS, load_json


def build_train_transform(dataset, extra):
    mean, std, size = STATS[dataset]
    aug = []
    if 'autoaug' in extra:
        policy = transforms.AutoAugmentPolicy.CIFAR10 if 'cifar' in dataset else transforms.AutoAugmentPolicy.IMAGENET
        aug.append(transforms.AutoAugment(policy))
    return transforms.Compose([
        transforms.RandomCrop(size, padding=4),
        transforms.RandomHorizontalFlip(),
        *aug,
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean, std),
    ])


def summarize(eval_records, task_acc, cls_acc, n_exposed):
    T = len(task_acc)
    bounds = [0] + n_exposed
    acc = np.zeros((T, T))
    for t in range(T):
        ca = np.array(cls_acc[t])
        for i in range(t + 1):
            acc[t, i] = ca[bounds[i]:bounds[i + 1]].mean()
    fm = float(np.mean([abs(acc[i, i] - acc[T - 1, i]) for i in range(T - 1)])) if T > 1 else 0.0
    return {
        'A_last': float(task_acc[-1]),
        'A_avg': float(np.mean(task_acc)),
        'A_auc': float(np.mean([r['acc'] for r in eval_records])),
        'FM': fm,
        'task_acc_matrix': acc.tolist(),
    }


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


def main():
    run_name = f'init{args.init_seed}_stream{args.stream_seed}' if args.split_seed else f'seed_{args.rnd_seed}'
    res_path = os.path.join(args.log_root, args.exp_name, args.dataset, args.mode,
                            f'memory_size_{args.memory_size}', run_name)
    os.makedirs(res_path, exist_ok=True)
    args.res_path = res_path
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(filename)s:%(lineno)d > %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(os.path.join(res_path, 'train_log.log'), mode='w')])
    logger = logging.getLogger()
    logger.info(args)
    with open(os.path.join(res_path, 'args.json'), 'w') as fp:
        json.dump(vars(args), fp, indent=1)

    torch.set_num_threads(args.n_threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    seed_all(args.init_seed)
    train_transform = build_train_transform(args.dataset, args.transforms)
    method = {'er': ER, 'dpcl': DPCL}[args.mode](args, device, train_transform)
    if args.split_seed:
        seed_all(10007 + args.stream_seed)
        stream_rng = random.Random(args.stream_seed)
    else:
        stream_rng = random
    test_list = load_json(args.root, args.dataset, 'val')

    task_acc, cls_acc, n_exposed = [], [], []
    stream_order = []
    samples_cnt = 0
    t0 = time()
    for task in range(args.n_tasks):
        method.cur_task = task
        logger.info(f'# Task {task}')
        stream = load_json(args.root, args.dataset, 'train', args.n_tasks, args.stream_seed, task)
        stream_rng.shuffle(stream)
        if args.debug:
            stream = stream[:640]
        stream_order.append([s['file_name'] for s in stream])
        for i, sample in enumerate(stream):
            samples_cnt += 1
            method.online_step(sample, samples_cnt)
            if samples_cnt % args.eval_period == 0 and i != len(stream) - 1:
                method.online_evaluate(test_list, samples_cnt)
        res = method.online_evaluate(test_list, samples_cnt, end_task=True)
        task_acc.append(res['avg_acc'])
        cls_acc.append(res['cls_acc'])
        n_exposed.append(len(method.exposed_classes))
        if args.save_ckpt:
            method.save_checkpoint(os.path.join(res_path, f'ckpt_task{task}.pt'))
        method.dump_dyn()

    with open(os.path.join(res_path, 'stream_order.json'), 'w') as fp:
        json.dump(stream_order, fp)
    summ = summarize(method.eval_records, task_acc, cls_acc, n_exposed)
    summ['train_time_sec'] = time() - t0
    logger.info(' | '.join(f'{k} {v:.4f}' for k, v in summ.items() if isinstance(v, float)))
    with open(os.path.join(res_path, 'summary.json'), 'w') as fp:
        json.dump({**summ, 'task_records': {'task_acc': task_acc, 'cls_acc': cls_acc, 'n_exposed': n_exposed,
                                            'exposed_classes': method.exposed_classes}}, fp)


if __name__ == '__main__':
    main()
