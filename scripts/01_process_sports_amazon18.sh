#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
RAW="/root/autodl-tmp/minionerec1/data"

cd "$CODE/data"

python amazon18_data_process.py \
  --dataset Sports_and_Outdoors \
  --user_k 5 \
  --item_k 5 \
  --st_year 1996 \
  --st_month 10 \
  --ed_year 2018 \
  --ed_month 10 \
  --reviews_file "$RAW/Sports_and_Outdoors.json" \
  --metadata_file "$RAW/meta_Sports_and_Outdoors.json" \
  --output_path "$CODE/data/Amazon18"
