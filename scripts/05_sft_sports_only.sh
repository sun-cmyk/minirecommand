#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
CATEGORY="Sports"
DATA_ROOT="$CODE/data/Amazon"
SID_ROOT="$CODE/data/Amazon18/Sports_and_Outdoors"

: "${BASE_MODEL:?Please export BASE_MODEL=/path/to/base/LLM first}"
OUTPUT_DIR="${OUTPUT_DIR:-$CODE/outputs/sft_sports}"
NUM_GPUS="${NUM_GPUS:-1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-3e-4}"
FREEZE_LLM="${FREEZE_LLM:-False}"

cd "$CODE"

train_file=$(ls -f "$DATA_ROOT/train/${CATEGORY}"*.csv | head -1)
eval_file=$(ls -f "$DATA_ROOT/valid/${CATEGORY}"*.csv | head -1)
sid_index_path="$SID_ROOT/Sports_and_Outdoors.index.json"
item_meta_path="$SID_ROOT/Sports_and_Outdoors.item.json"

mkdir -p "$OUTPUT_DIR"

echo "train_file=$train_file"
echo "eval_file=$eval_file"
echo "sid_index_path=$sid_index_path"
echo "item_meta_path=$item_meta_path"
echo "output_dir=$OUTPUT_DIR"

if [[ "$NUM_GPUS" -gt 1 ]]; then
  torchrun --nproc_per_node "$NUM_GPUS" sft.py \
    --base_model "$BASE_MODEL" \
    --batch_size "$BATCH_SIZE" \
    --micro_batch_size "$MICRO_BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --learning_rate "$LEARNING_RATE" \
    --train_file "$train_file" \
    --eval_file "$eval_file" \
    --output_dir "$OUTPUT_DIR" \
    --category "$CATEGORY" \
    --train_from_scratch False \
    --seed 42 \
    --sid_index_path "$sid_index_path" \
    --item_meta_path "$item_meta_path" \
    --freeze_LLM "$FREEZE_LLM"
else
  python sft.py \
    --base_model "$BASE_MODEL" \
    --batch_size "$BATCH_SIZE" \
    --micro_batch_size "$MICRO_BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --learning_rate "$LEARNING_RATE" \
    --train_file "$train_file" \
    --eval_file "$eval_file" \
    --output_dir "$OUTPUT_DIR" \
    --category "$CATEGORY" \
    --train_from_scratch False \
    --seed 42 \
    --sid_index_path "$sid_index_path" \
    --item_meta_path "$item_meta_path" \
    --freeze_LLM "$FREEZE_LLM"
fi
