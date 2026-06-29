#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
DATASET="Sports_and_Outdoors"
DATA_ROOT="$CODE/data/Amazon18/$DATASET"
EMB_PATH="$DATA_ROOT/${DATASET}.emb-qwen-td.npy"

: "${RQ_PLUS_CKPT:?Please export RQ_PLUS_CKPT=/path/to/best_loss_model.pth first}"
DEVICE="${DEVICE:-cuda:0}"

cd "$CODE/rq"
python generate_indices_plus.py \
  --data_path "$EMB_PATH" \
  --ckpt_path "$RQ_PLUS_CKPT" \
  --num_emb_list 256 256 256 \
  --e_dim "${E_DIM:-2560}" \
  --device "$DEVICE"
