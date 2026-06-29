#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
CATEGORY="Sports"
DATA_ROOT="$CODE/data/Amazon"

MODEL_PATH="${MODEL_PATH:-$CODE/outputs/sft_sports/final_checkpoint}"
BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
NUM_BEAMS="${NUM_BEAMS:-50}"
CUDA_LIST="${CUDA_LIST:-0}"

cd "$CODE"

test_file=$(ls -f "$DATA_ROOT/test/${CATEGORY}"*.csv | head -1)
info_file=$(ls -f "$DATA_ROOT/info/${CATEGORY}"*.txt | head -1)
exp_name_clean=$(basename "$MODEL_PATH")
temp_dir="$CODE/temp/${CATEGORY}-${exp_name_clean}"
output_dir="$CODE/results/${exp_name_clean}"
mkdir -p "$temp_dir" "$output_dir"

python ./split.py --input_path "$test_file" --output_path "$temp_dir" --cuda_list "$CUDA_LIST"

for i in ${CUDA_LIST//,/ }
do
  if [[ -f "$temp_dir/${i}.csv" ]]; then
    CUDA_VISIBLE_DEVICES=$i python -u ./evaluate.py \
      --base_model "$MODEL_PATH" \
      --info_file "$info_file" \
      --category "$CATEGORY" \
      --test_data_path "$temp_dir/${i}.csv" \
      --result_json_data "$temp_dir/${i}.json" \
      --batch_size "$BATCH_SIZE" \
      --num_beams "$NUM_BEAMS" \
      --max_new_tokens 256 \
      --temperature 1.0 \
      --guidance_scale 1.0 \
      --length_penalty 0.0 &
  fi
done
wait

actual_cuda_list=$(ls "$temp_dir"/*.json 2>/dev/null | sed 's/.*\///g' | sed 's/\.json//g' | tr '\n' ',' | sed 's/,$//')
python ./merge.py --input_path "$temp_dir" --output_path "$output_dir/final_result_${CATEGORY}.json" --cuda_list "$actual_cuda_list"
python ./calc.py --path "$output_dir/final_result_${CATEGORY}.json" --item_path "$info_file"

echo "Results saved to: $output_dir/final_result_${CATEGORY}.json"
