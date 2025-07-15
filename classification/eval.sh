#!/bin/bash -e
LOG_NAME=$(date +"%m-%d_%H-%M-%S")
LOG_OUTDIR="logs/test-$LOG_NAME"
echo $LOG_OUTDIR
mkdir $LOG_OUTDIR

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc_per_node=8 \
  main.py \
  --config configs/metaspikformer_8_512_T1_ham.yaml \
  --output_dir "$LOG_OUTDIR" \
  --resume "logs/55M_kd_T1_ham.pth" \
  --seed 0 \
  --dist_eval \
  --eval




