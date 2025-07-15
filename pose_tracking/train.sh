#!/bin/bash -e
LOG_NAME=$(date +"%m-%d_%H-%M-%S")
LOG_OUTDIR="logs/$LOG_NAME"
echo $LOG_OUTDIR
mkdir $LOG_OUTDIR
mkdir "$LOG_OUTDIR/code"
rsync -a * $LOG_OUTDIR/code --exclude "logs" --exclude "logs/*" --exclude "__pycache__" --exclude "__pycache__/*" 

# torchrun --standalone --rdzv_endpoint=29400 --nproc_per_node=2 \
#   main.py \
#   --config configs/config_15M.yaml \
#   --output_dir "$LOG_OUTDIR" \
#   --resume "" \
#   --visible_gpus 2,3 \
#   --seed 42

nohup torchrun --rdzv_backend=c10d --rdzv_endpoint=localhost:29460 --nnodes=1 --nproc_per_node=4 \
  main.py \
  --config configs/config_55M_ham.yaml \
  --output_dir "$LOG_OUTDIR" \
  --resume "" \
  --visible_gpus 4,5,6,7 \
  --seed 42 \
> "$LOG_OUTDIR/printlog.txt" 2>&1 &