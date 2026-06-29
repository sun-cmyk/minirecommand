#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
DATASET="Sports_and_Outdoors"
DATA_ROOT="$CODE/data/Amazon18/$DATASET"
EMB_PATH="$DATA_ROOT/${DATASET}.emb-qwen-td.npy"
CODEBOOK_PATH="$DATA_ROOT/${DATASET}.codebooks_constrained.npz"
CKPT_DIR="$CODE/rq/output/$DATASET"
DEVICE="${DEVICE:-cuda:0}"

cd "$CODE/rq"

python rqkmeans_plus.py \
  --data_path "$EMB_PATH" \
  --pretrained_codebook_path "$CODEBOOK_PATH" \
  --num_emb_list 256 256 256 \
  --e_dim "${E_DIM:-2560}" \
  --lr "${RQ_PLUS_LR:-1e-4}" \
  --epochs "${RQ_PLUS_EPOCHS:-300}" \
  --batch_size "${RQ_PLUS_BATCH_SIZE:-2048}" \
  --device "$DEVICE" \
  --ckpt_dir "$CKPT_DIR"

echo "After training, run generate_indices_plus.py with the best checkpoint if you want to replace the constrained index."
