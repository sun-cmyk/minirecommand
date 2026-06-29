#!/usr/bin/env bash
set -euo pipefail

CODE="/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft"
BASE_QWEN="/root/autodl-tmp/models/qwen/Qwen2-1___5B"
TRAIN_FILE="$CODE/data/Amazon/train/Sports_5_2016-10-2018-11.csv"
EVAL_FILE="$CODE/data/Amazon/valid/Sports_5_2016-10-2018-11.csv"
SID_INDEX="$CODE/data/Amazon18/Sports_and_Outdoors/Sports_and_Outdoors.index.json"
ITEM_META="$CODE/data/Amazon18/Sports_and_Outdoors/Sports_and_Outdoors.item.json"
LOG_DIR="$CODE/logs"
OUT_DIR="$CODE/outputs"
CURRENT_PID_FILE="$CODE/logs/current_sports_train.pid"
CURRENT_STAGE_FILE="$CODE/logs/current_sports_train.stage"
ORCH_LOG="$CODE/logs/sports_full_orchestrator.log"

export PATH="/root/miniconda3/bin:$PATH"
export WANDB_DISABLED=true
export HF_HOME="/root/autodl-tmp/hf_cache"
export TRANSFORMERS_CACHE="/root/autodl-tmp/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export MINIONEREC_LAZY_TOKENIZE=1

mkdir -p "$LOG_DIR" "$OUT_DIR"
cd "$CODE"

log() {
  printf '[%(%F %T)T] %s\n' -1 "$*" | tee -a "$ORCH_LOG"
}

wait_for_pid() {
  local pid="$1"
  local stage="$2"
  local log_file="$3"
  log "Waiting for $stage PID=$pid"
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
  if grep -q "Traceback\\|RuntimeError\\|CUDA out of memory\\|No space left" "$log_file"; then
    log "$stage failed; see $log_file"
    exit 1
  fi
  if ! grep -q "train_runtime" "$log_file"; then
    log "$stage ended but train_runtime not found; see $log_file"
    exit 1
  fi
  log "$stage completed"
}

cleanup_stage_checkpoints() {
  local stage_dir="$1"
  find "$stage_dir" -maxdepth 1 -type d -name 'checkpoint-*' -print -exec rm -rf {} +
  rm -rf "$stage_dir/runs"
}

run_stage() {
  local stage="$1"
  local base_model="$2"
  local sample="$3"
  local eval_sample="$4"
  local batch_size="$5"
  local epochs="$6"
  local output_dir="$OUT_DIR/$stage"
  local log_file="$LOG_DIR/${stage}.log"

  log "Starting $stage sample=$sample eval_sample=$eval_sample batch_size=$batch_size epochs=$epochs base=$base_model"
  rm -rf "$output_dir"
  echo "$stage" > "$CURRENT_STAGE_FILE"

  python sft.py \
    --base_model "$base_model" \
    --train_file "$TRAIN_FILE" \
    --eval_file "$EVAL_FILE" \
    --output_dir "$output_dir" \
    --category Sports \
    --sid_index_path "$SID_INDEX" \
    --item_meta_path "$ITEM_META" \
    --sample "$sample" \
    --eval_sample "$eval_sample" \
    --batch_size "$batch_size" \
    --micro_batch_size 1 \
    --num_epochs "$epochs" \
    --learning_rate 3e-4 \
    --cutoff_len 256 \
    --train_from_scratch False \
    --freeze_LLM False > "$log_file" 2>&1 &

  local pid=$!
  echo "$pid" > "$CURRENT_PID_FILE"
  wait_for_pid "$pid" "$stage" "$log_file"
  cleanup_stage_checkpoints "$output_dir"
  sync
  df -h /root/autodl-tmp | tee -a "$ORCH_LOG"
  if [ ! -d "$output_dir/final_checkpoint" ]; then
    log "$stage missing final_checkpoint"
    exit 1
  fi
}

log "Sports full orchestrator started"

if [ "${WAIT_PID:-}" != "" ]; then
  wait_for_pid "$WAIT_PID" "sft_sports_stage1_sample5k_existing" "$LOG_DIR/sft_sports_stage1_sample5k.log"
  cleanup_stage_checkpoints "$OUT_DIR/sft_sports_stage1_sample5k"
fi

log "Running lazy smoke before larger stages"
rm -rf "$OUT_DIR/sft_sports_lazy_smoke"
python sft.py \
  --base_model "$OUT_DIR/sft_sports_stage1_sample5k/final_checkpoint" \
  --train_file "$TRAIN_FILE" \
  --eval_file "$EVAL_FILE" \
  --output_dir "$OUT_DIR/sft_sports_lazy_smoke" \
  --category Sports \
  --sid_index_path "$SID_INDEX" \
  --item_meta_path "$ITEM_META" \
  --sample 16 \
  --eval_sample 16 \
  --batch_size 4 \
  --micro_batch_size 1 \
  --num_epochs 1 \
  --learning_rate 3e-4 \
  --cutoff_len 256 \
  --train_from_scratch False \
  --freeze_LLM False > "$LOG_DIR/sft_sports_lazy_smoke.log" 2>&1
cleanup_stage_checkpoints "$OUT_DIR/sft_sports_lazy_smoke"
rm -rf "$OUT_DIR/sft_sports_lazy_smoke"
log "Lazy smoke completed"

run_stage "sft_sports_stage2_sample50k" \
  "$OUT_DIR/sft_sports_stage1_sample5k/final_checkpoint" \
  50000 5000 64 1

rm -rf "$OUT_DIR/sft_sports_stage1_sample5k"
log "Removed stage1 output after stage2 completed"

run_stage "sft_sports_full_epoch1" \
  "$OUT_DIR/sft_sports_stage2_sample50k/final_checkpoint" \
  -1 5000 128 1

log "Sports full training completed"
