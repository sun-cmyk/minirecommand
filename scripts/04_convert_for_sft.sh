#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
DATASET="Sports_and_Outdoors"
CATEGORY="Sports"
DATA_ROOT="$CODE/data/Amazon18/$DATASET"
OUT_ROOT="$CODE/data/Amazon"

cd "$CODE"

python convert_dataset.py \
  --dataset_name "$DATASET" \
  --data_dir "$DATA_ROOT" \
  --output_dir "$OUT_ROOT" \
  --category "$CATEGORY" \
  --seed "${SEED:-42}"

echo "SFT files are under: $OUT_ROOT/{train,valid,test,info}"
