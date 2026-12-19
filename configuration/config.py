import argparse

DATASET_DEFAULTS = {
    'cifar100': dict(n_tasks=5, online_iter=3, batchsize=16, eval_period=500, use_amp=0,
                     sigma_a=0.2, sigma_m=0.1, pfi_layers='0,1', swag_scale=0.5, test_scale=0.25),
    'cifar100_sc': dict(n_tasks=5, online_iter=3, batchsize=16, eval_period=500, use_amp=0,
                        sigma_a=0.2, sigma_m=0.1, pfi_layers='0,1', swag_scale=0.5, test_scale=0.25),
    'imagenet100': dict(n_tasks=10, online_iter=0.25, batchsize=64, eval_period=2500, use_amp=1,
                        sigma_a=0.4, sigma_m=0.2, pfi_layers='0,1,2', swag_scale=1.0, test_scale=1.0),
}
MODE_TRANSFORMS = {'er': [], 'dpcl': ['autoaug']}


def base_parser(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='dpcl', choices=['er', 'dpcl'])
    p.add_argument('--dataset', default='cifar100', choices=list(DATASET_DEFAULTS))
    p.add_argument('--rnd_seed', type=int, default=1)
    p.add_argument('--memory_size', type=int, default=2000)
    p.add_argument('--root', default='.')
    p.add_argument('--log_root', default='./results')
    p.add_argument('--exp_name', default='exp')
    p.add_argument('--gpu_idx', default='0')
    p.add_argument('--n_threads', type=int, default=2)
    p.add_argument('--debug', type=int, default=0)

    p.add_argument('--model_name', default='resnet34', choices=['resnet18', 'resnet34'])
    p.add_argument('--n_tasks', type=int)
    p.add_argument('--online_iter', type=float)
    p.add_argument('--batchsize', type=int)
    p.add_argument('--temp_batchsize', type=int)
    p.add_argument('--eval_period', type=int)
    p.add_argument('--eval_batchsize', type=int, default=512)
    p.add_argument('--use_amp', type=int)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--lr_gamma', type=float, default=0.9999)
    p.add_argument('--transforms', nargs='*', choices=['autoaug', 'cutmix'])

    p.add_argument('--use_pfi', type=int, default=1)
    p.add_argument('--sigma_a', type=float)
    p.add_argument('--sigma_m', type=float)
    p.add_argument('--pfi_layers', type=str)
    p.add_argument('--mix_alpha', type=float, default=1.0)
    p.add_argument('--loss_ema', type=float, default=0.9)

    p.add_argument('--use_bsc', type=int, default=1)
    p.add_argument('--n_heads', type=int, default=5)
    p.add_argument('--swag_period', type=int, default=10)
    p.add_argument('--swag_rank', type=int, default=10)
    p.add_argument('--swag_samples', type=int, default=10)
    p.add_argument('--swag_scale', type=float)
    p.add_argument('--test_scale', type=float)

    p.add_argument('--use_pima', type=int, default=1)
    p.add_argument('--mi_gamma', type=float, default=0.1)
    p.add_argument('--lr_omega', type=float, default=1.003)
    p.add_argument('--lr_min_ratio', type=float, default=0.01)
    p.add_argument('--lr_max_ratio', type=float, default=1.0)

    p.add_argument('--init_seed', type=int, default=None)
    p.add_argument('--stream_seed', type=int, default=None)
    p.add_argument('--save_ckpt', type=int, default=0)
    p.add_argument('--log_dyn', type=int, default=0)
    p.add_argument('--pima_from_swag_only', type=int, default=0)
    p.add_argument('--n_pima_samples', type=int, default=5)

    args = p.parse_args(argv)
    args.split_seed = args.init_seed is not None or args.stream_seed is not None
    if args.init_seed is None:
        args.init_seed = args.rnd_seed
    if args.stream_seed is None:
        args.stream_seed = args.rnd_seed
    if args.pima_from_swag_only:
        args.n_heads = 1
        args.use_bsc = 0
    for k, v in DATASET_DEFAULTS[args.dataset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.transforms is None:
        args.transforms = MODE_TRANSFORMS[args.mode]
    if args.temp_batchsize is None:
        args.temp_batchsize = args.batchsize // 2
    return args
