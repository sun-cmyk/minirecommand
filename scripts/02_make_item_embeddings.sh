#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
DATASET="Sports_and_Outdoors"
DATA_ROOT="$CODE/data/Amazon18/$DATASET"

EMB_MODEL_PATH="${EMB_MODEL_PATH:-Qwen/Qwen3-Embedding-4B}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
MAX_SENT_LEN="${MAX_SENT_LEN:-128}"
PLM_NAME="${PLM_NAME:-qwen}"
POOLING="${POOLING:-last}"
PADDING_SIDE="${PADDING_SIDE:-left}"
NORMALIZE_FLAG="${NORMALIZE_FLAG:---normalize_embeddings}"

cd "$CODE/rq/text2emb"

accelerate launch --num_processes "$NUM_PROCESSES" amazon_text2emb.py \
  --dataset "$DATASET" \
  --root "$DATA_ROOT" \
  --plm_name "$PLM_NAME" \
  --plm_checkpoint "$EMB_MODEL_PATH" \
  --max_sent_len "$MAX_SENT_LEN" \
  --pooling "$POOLING" \
  --padding_side "$PADDING_SIDE" \
  "$NORMALIZE_FLAG"
