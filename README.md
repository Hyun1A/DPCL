# Doubly Perturbed Task-Free Continual Learning (AAAI 2024)

## Installation
```
conda create -n DPCL python=3.8
conda activate DPCL
pip install -r requirements.txt
```

## Data
```
python dataset/prepare_cifar100.py --raw <uoft-cs/cifar100 parquet dir> --out datasets
python dataset/prepare_imagenet100.py --raw <evanarlian/imagenet_1k_resized_256 parquet dir> \
    --wnids dataset/imagenet100_wnids.txt --out datasets
for d in cifar100 cifar100_sc imagenet100; do
    python dataset/make_collections.py --dataset $d --datasets_root datasets --out collections
done
```

## Run
```
./scripts/run.sh EXP {er|dpcl} {cifar100|cifar100_sc|imagenet100} SEED GPU
```
All runs:
```
python scripts/make_jobs.py --exp_name final > jobs.txt
python scripts/run_queue.py jobs.txt --gpus 0 1 2 3 --slots 4
python scripts/summarize.py --exp final --out results/final/summary
```

Ablations: `--use_pfi 0`, `--use_bsc 0`, `--use_pima 0`.

## Analysis
```
python main.py --exp_name ed2 --mode {er|dpcl} --dataset cifar100 --init_seed I --stream_seed S \
    --gpu_idx GPU --save_ckpt 1 --log_dyn 1
python analysis/ed1_delta.py --dataset cifar100 --seeds 1 2 3 4 5 --ckpt_exp ed2 --out results/ed1
python analysis/ed4_boundary.py --out results/ed4/boundary.json
python analysis/ed4_flat.py --exp ed2 --seeds 1 2 3 --out results/ed4/flat.json
python analysis/collect.py
python analysis/summ_dyn.py --exps ed2 --out results/summ
```

## Paper
https://arxiv.org/abs/2312.13027
