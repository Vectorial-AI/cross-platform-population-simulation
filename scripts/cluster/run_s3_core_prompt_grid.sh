#!/usr/bin/env bash
# Complete the Study 3 prompt-condition grid for the four core architectures.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
DATA="$ROOT/data/study3"
RUN="$ROOT/runs/study3"
ASPECTS="$DATA/training/target_lm_aspect.train.jsonl"
LOG_DIR="$RUN/core_prompt_grid_logs"
STATUS_DIR="$LOG_DIR/status"
mkdir -p "$LOG_DIR" "$STATUS_DIR"

run_job() {
  local job="$1"
  shift
  local log="$LOG_DIR/$job.log"
  if [[ -f "$STATUS_DIR/$job.ok" ]]; then
    return 0
  fi
  rm -f "$STATUS_DIR/$job.running" "$STATUS_DIR/$job.failed"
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
  local gpu="$1" fn="$2" variant="$3" mode="$4" tag="$5"
  shift 5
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

queue0() {
  run_job lora_target_lm_source_free \
    transfer 0 lora target_lm source_free core_target_lm_source_free_n4 \
    HARNESS_LORA_ADAPTER="$ROOT/runs/checkpoints/s3_lora_target_lm/best"
  run_job lora_target_lm_paired_source_free \
    transfer 0 lora target_lm_paired source_free core_target_lm_paired_source_free_n4 \
    HARNESS_LORA_ADAPTER="$ROOT/runs/checkpoints/s3_lora_target_lm_paired/best"
}

queue1() {
  run_job lora_target_lm_aspect_aspect_only \
    transfer 1 lora target_lm_aspect aspect core_target_lm_aspect_aspect_only_n4 \
    HARNESS_LORA_ADAPTER="$ROOT/runs/checkpoints/s3_lora_target_lm_aspect/best"
  run_job lora_target_lm_aspect_aspect_source \
    transfer 1 lora target_lm_aspect aspect_source core_target_lm_aspect_aspect_source_n4 \
    HARNESS_LORA_ADAPTER="$ROOT/runs/checkpoints/s3_lora_target_lm_aspect/best"
}

queue2() {
  run_job soft_prompt_target_lm_source_free \
    transfer 2 soft_prompt target_lm source_free core_target_lm_source_free_n4 \
    HARNESS_SOFT_PROMPT_DIR="$ROOT/runs/checkpoints/s3_sp_target_lm/best"
  run_job soft_prompt_target_lm_paired_source_free \
    transfer 2 soft_prompt target_lm_paired source_free core_target_lm_paired_source_free_n4 \
    HARNESS_SOFT_PROMPT_DIR="$ROOT/runs/checkpoints/s3_sp_target_lm_paired/best"
}

queue3() {
  run_job soft_prompt_target_lm_aspect_aspect_only \
    transfer 3 soft_prompt target_lm_aspect aspect core_target_lm_aspect_aspect_only_n4 \
    HARNESS_SOFT_PROMPT_DIR="$ROOT/runs/checkpoints/s3_sp_target_lm_aspect/best"
  run_job soft_prompt_target_lm_aspect_aspect_source \
    transfer 3 soft_prompt target_lm_aspect aspect_source core_target_lm_aspect_aspect_source_n4 \
    HARNESS_SOFT_PROMPT_DIR="$ROOT/runs/checkpoints/s3_sp_target_lm_aspect/best"
}

queue4() {
  run_job steering_target_lm_source_free \
    transfer 4 steering target_lm source_free core_target_lm_source_free_n4 \
    HARNESS_STEERING_VARIANT=target_lm \
    HARNESS_STEERING_ARTIFACT="$RUN/steering/steering.target_lm.pt"
  run_job steering_target_lm_paired_source_free \
    transfer 4 steering target_lm_paired source_free core_target_lm_paired_source_free_n4 \
    HARNESS_STEERING_VARIANT=target_lm_paired \
    HARNESS_STEERING_ARTIFACT="$RUN/steering/steering.target_lm_paired.pt"
}

queue5() {
  run_job steering_target_lm_aspect_aspect_only \
    transfer 5 steering target_lm_aspect aspect core_target_lm_aspect_aspect_only_n4 \
    HARNESS_STEERING_VARIANT=target_lm_aspect \
    HARNESS_STEERING_ARTIFACT="$RUN/steering/steering.target_lm_aspect.pt"
  run_job steering_target_lm_aspect_aspect_source \
    transfer 5 steering target_lm_aspect aspect_source core_target_lm_aspect_aspect_source_n4 \
    HARNESS_STEERING_VARIANT=target_lm_aspect \
    HARNESS_STEERING_ARTIFACT="$RUN/steering/steering.target_lm_aspect.pt"
}

queue6() {
  run_job loreft_target_lm_paired_source_free \
    transfer 6 loreft target_lm_paired source_free core_target_lm_paired_source_free_n4 \
    HARNESS_LOREFT_ADAPTER="$ROOT/runs/checkpoints/loreft-target_lm_paired-r4-all-f1l1/best"
}

queue7() {
  local ckpt="$ROOT/runs/checkpoints/s3_loreft_target_lm_aspect"
  run_job loreft_target_lm_aspect_train \
    env CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" src/transfer_eval/methods/loreft/train.py \
        --variant target_lm_aspect \
        --data-dir "$DATA/training" \
        --ckpt-dir "$ckpt"
  if [[ ! -f "$ckpt/best/adapter.pt" ]]; then
    echo "$(date -Is) FAIL(no best adapter) loreft_target_lm_aspect_inference" \
      > "$STATUS_DIR/loreft_target_lm_aspect_inference.failed"
    return 1
  fi
  run_job loreft_target_lm_aspect_aspect_only \
    transfer 7 loreft target_lm_aspect aspect core_target_lm_aspect_aspect_only_n4 \
    HARNESS_LOREFT_ADAPTER="$ckpt/best"
  run_job loreft_target_lm_aspect_aspect_source \
    transfer 7 loreft target_lm_aspect aspect_source core_target_lm_aspect_aspect_source_n4 \
    HARNESS_LOREFT_ADAPTER="$ckpt/best"
}

case "${1:-all}" in
  all)
    queue0 &
    queue1 &
    queue2 &
    queue3 &
    queue4 &
    queue5 &
    queue6 &
    queue7 &
    wait
    ;;
  core_inference)
    queue4 &
    queue5 &
    queue6 &
    queue7 &
    wait
    ;;
  *)
    echo "usage: $0 [all|core_inference]" >&2
    exit 2
    ;;
esac
