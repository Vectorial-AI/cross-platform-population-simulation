#!/usr/bin/env bash
# Recreate missing Study 3 LoRA/soft-prompt weights, then run both prompt conditions.
#
# The archived s3_lora_* and s3_sp_* directories contain metadata but no learned
# tensors.  This script deliberately writes new directories so the incomplete
# historical artifacts remain available for audit.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
DATA="$ROOT/data/study3"
TRAIN="$DATA/training"
RUN="$ROOT/runs/study3"
ASPECTS="$TRAIN/target_lm_aspect.train.jsonl"
LOG_DIR="$RUN/core_prompt_grid_retrain_logs"
STATUS_DIR="$LOG_DIR/status"
mkdir -p "$LOG_DIR" "$STATUS_DIR"

run_job() {
  local job="$1"
  shift
  local log="$LOG_DIR/$job.log"
  if [[ -f "$STATUS_DIR/$job.ok" ]]; then
    return 0
  fi
  rm -f "$STATUS_DIR/$job.ok" "$STATUS_DIR/$job.failed"
  rm -f "$STATUS_DIR/$job.running"
  echo "$(date -Is) START $job" > "$STATUS_DIR/$job.running"
  if "$@" > "$log" 2>&1; then
    echo "$(date -Is) OK $job" > "$STATUS_DIR/$job.ok"
    rm -f "$STATUS_DIR/$job.running"
  else
    local code=$?
    echo "$(date -Is) FAIL($code) $job" > "$STATUS_DIR/$job.failed"
    rm -f "$STATUS_DIR/$job.running"
    return "$code"
  fi
}

transfer() {
  local gpu="$1" fn="$2" mode="$3" tag="$4"
  shift 4
  env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONPATH=src \
    HARNESS_INFERENCE_MODE="$mode" \
    HARNESS_ASPECT_PROFILE_FILE="$ASPECTS" \
    "$@" \
    "$PY" -m transfer_eval.cli \
      --data-dir "$DATA" --run-dir "$RUN" transfer \
      --fn "$fn" --split heldout --n-samples 4 --tag "$tag"
}

train_lora() {
  local gpu="$1" variant="$2" ckpt="$3"
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src:scripts/cluster" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" src/transfer_eval/methods/lora/train.py \
      --variant "$variant" \
      --config all-r16 \
      --data-dir "$TRAIN" \
      --ckpt-dir "$ckpt" \
      --epochs 12 --patience 3 --max-length 768 --prompt-budget 512 \
      --grad-accum 8 --lr 0.0001 --seed 17
}

train_soft_prompt() {
  local gpu="$1" variant="$2" ckpt="$3" tokens="$4" lr="$5" init="$6"
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src:scripts/cluster" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" src/transfer_eval/methods/soft_prompt/train.py \
      --variant "$variant" \
      --n-virtual-tokens "$tokens" --lr "$lr" --init "$init" \
      --epochs 20 --patience 4 --grad-accum 8 --max-length 768 \
      --save-every 50 --seed 0 \
      --data-dir "$TRAIN" --ckpt-dir "$ckpt"
}

lora_queue() {
  local gpu="$1" variant="$2"
  local ckpt="$ROOT/runs/checkpoints/s3_grid_lora_$variant"
  run_job "lora_${variant}_retrain" train_lora "$gpu" "$variant" "$ckpt" || return
  if [[ ! -f "$ckpt/best/adapter_model.safetensors" && ! -f "$ckpt/best/adapter_model.bin" ]]; then
    echo "$(date -Is) FAIL(no learned weights) lora_${variant}_inference" \
      > "$STATUS_DIR/lora_${variant}_inference.failed"
    return 1
  fi
  if [[ "$variant" == "target_lm_aspect" ]]; then
    run_job "lora_${variant}_aspect_only" \
      transfer "$gpu" lora aspect "grid_retrained_${variant}_aspect_only_n4" \
      HARNESS_LORA_ADAPTER="$ckpt/best" || return
    run_job "lora_${variant}_aspect_source" \
      transfer "$gpu" lora aspect_source "grid_retrained_${variant}_aspect_source_n4" \
      HARNESS_LORA_ADAPTER="$ckpt/best"
  else
    run_job "lora_${variant}_source_free" \
      transfer "$gpu" lora source_free "grid_retrained_${variant}_source_free_n4" \
      HARNESS_LORA_ADAPTER="$ckpt/best" || return
    run_job "lora_${variant}_source" \
      transfer "$gpu" lora source "grid_retrained_${variant}_source_n4" \
      HARNESS_LORA_ADAPTER="$ckpt/best"
  fi
}

soft_queue() {
  local gpu="$1" variant="$2" tokens="$3" lr="$4" init="$5"
  local ckpt="$ROOT/runs/checkpoints/s3_grid_sp_$variant"
  run_job "soft_prompt_${variant}_retrain" \
    train_soft_prompt "$gpu" "$variant" "$ckpt" "$tokens" "$lr" "$init" || return
  if [[ ! -f "$ckpt/best/adapter_model.safetensors" && ! -f "$ckpt/best/adapter_model.bin" ]]; then
    echo "$(date -Is) FAIL(no learned weights) soft_prompt_${variant}_inference" \
      > "$STATUS_DIR/soft_prompt_${variant}_inference.failed"
    return 1
  fi
  if [[ "$variant" == "target_lm_aspect" ]]; then
    run_job "soft_prompt_${variant}_aspect_only" \
      transfer "$gpu" soft_prompt aspect "grid_retrained_${variant}_aspect_only_n4" \
      HARNESS_SOFT_PROMPT_DIR="$ckpt/best" || return
    run_job "soft_prompt_${variant}_aspect_source" \
      transfer "$gpu" soft_prompt aspect_source "grid_retrained_${variant}_aspect_source_n4" \
      HARNESS_SOFT_PROMPT_DIR="$ckpt/best"
  else
    run_job "soft_prompt_${variant}_source_free" \
      transfer "$gpu" soft_prompt source_free "grid_retrained_${variant}_source_free_n4" \
      HARNESS_SOFT_PROMPT_DIR="$ckpt/best" || return
    run_job "soft_prompt_${variant}_source" \
      transfer "$gpu" soft_prompt source "grid_retrained_${variant}_source_n4" \
      HARNESS_SOFT_PROMPT_DIR="$ckpt/best"
  fi
}

queue0() {
  lora_queue 0 target_lm
  soft_queue 0 target_lm_paired 32 0.01 text
}

queue1() {
  lora_queue 1 target_lm_paired
  soft_queue 1 target_lm_aspect 32 0.01 text
}

queue2() {
  lora_queue 2 target_lm_aspect
}

queue3() {
  soft_queue 3 target_lm 64 0.003 sampled_vocab
}

case "${1:-all}" in
  all)
    queue0 &
    queue1 &
    queue2 &
    queue3 &
    wait
    ;;
  soft_target)
    queue3
    ;;
  *)
    echo "usage: $0 [all|soft_target]" >&2
    exit 2
    ;;
esac
