#!/bin/bash
EXP_NAME=$1
MODE=$2
DATASET=$3
SEED=$4
GPU_IDX=$5
shift 5
python main.py --exp_name $EXP_NAME --mode $MODE --dataset $DATASET --rnd_seed $SEED --gpu_idx $GPU_IDX "$@"
