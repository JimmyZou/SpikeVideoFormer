#!/bin/bash -e
LOG_NAME=$(date +"%m-%d_%H-%M-%S")
LOG_OUTDIR="logs/$LOG_NAME"
echo $LOG_OUTDIR
mkdir $LOG_OUTDIR
mkdir "$LOG_OUTDIR/code"
rsync -a * $LOG_OUTDIR/code --exclude "logs" --exclude "logs/*" --exclude "__pycache__" --exclude "__pycache__/*" 

# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
#   main.py \
#   --config configs/metaspikformer_8_256_finetune_T4.yaml \
#   --output_dir "$LOG_OUTDIR" \
#   --resume "" \
#   --seed 42 \
#   --dist_eval

nohup torchrun --rdzv_backend=c10d --rdzv_endpoint=localhost:29460 --nnodes=1 --nproc_per_node=8 \
  main.py \
  --config configs/metaspikformer_8_512_finetune_T4_ham.yaml \
  --output_dir "$LOG_OUTDIR" \
  --resume "logs/12-18_13-49-24/ckpt/best.pth" \
  --seed 42 \
  --dist_eval \
> "$LOG_OUTDIR/printlog.txt" 2>&1 &
