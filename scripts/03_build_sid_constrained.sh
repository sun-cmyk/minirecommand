#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
DATASET="Sports_and_Outdoors"
DATA_ROOT="$CODE/data/Amazon18/$DATASET"

cd "$CODE/rq"

python rqkmeans_constrained.py \
  --root "$DATA_ROOT" \
  --dataset "$DATASET" \
  --k "${SID_K:-256}" \
  --l "${SID_L:-3}" \
  --max_iter "${SID_MAX_ITER:-50}" \
  --seed "${SEED:-42}" \
  --verbose

echo "SID index generated at: $DATA_ROOT/${DATASET}.index.json"
