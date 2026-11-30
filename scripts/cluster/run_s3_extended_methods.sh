#!/usr/bin/env bash
# Complete the Study 3 grid for Angular Steering, Residual Prompt Tuning, and SPoT.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
DATA="$ROOT/data/study3"
TRAIN="$DATA/training"
SPOT_SOURCE="$DATA/training_spot_source"
RUN="$ROOT/runs/study3"
ASPECTS="$TRAIN/target_lm_aspect.train.jsonl"
ANGULAR_DIR="$RUN/angular_steering"
LOG_DIR="$RUN/extended_methods_logs"
STATUS_DIR="$LOG_DIR/status"
mkdir -p "$ANGULAR_DIR" "$LOG_DIR" "$STATUS_DIR"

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
  local gpu="$1" fn="$2" mode="$3" tag="$4"
  shift 4
  env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONPATH=src \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HARNESS_INFERENCE_MODE="$mode" \
    HARNESS_ASPECT_PROFILE_FILE="$ASPECTS" \
    "$@" \
    "$PY" -u -m transfer_eval.cli \
      --data-dir "$DATA" --run-dir "$RUN" transfer \
      --fn "$fn" --split heldout --n-samples 4 --tag "$tag"
}

infer_pair() {
  local gpu="$1" fn="$2" variant="$3" tag_prefix="$4"
  shift 4
  if [[ "$variant" == "target_lm_aspect" ]]; then
    run_job "${tag_prefix}_aspect_only" \
      transfer "$gpu" "$fn" aspect "${tag_prefix}_aspect_only_n4" "$@" || return
    run_job "${tag_prefix}_aspect_source" \
      transfer "$gpu" "$fn" aspect_source "${tag_prefix}_aspect_source_n4" "$@"
  else
    run_job "${tag_prefix}_source_free" \
      transfer "$gpu" "$fn" source_free "${tag_prefix}_source_free_n4" "$@" || return
    run_job "${tag_prefix}_source" \
      transfer "$gpu" "$fn" source "${tag_prefix}_source_n4" "$@"
  fi
}

fit_angular() {
  local gpu="$1" variant="$2" artifact="$3"
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src:scripts/cluster" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u -m transfer_eval.methods.angular_steering.fit \
      --variant "$variant" --data-dir "$DATA" --out "$artifact" \
      --max-length 768 --save-every 25 --load-in-4bit \
      --ckpt-dir "$ROOT/runs/checkpoints/s3_angular_steering_$variant"
}

sweep_angular() {
  local gpu="$1" variant="$2" artifact="$3"
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src:scripts/cluster" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u -m transfer_eval.methods.angular_steering.sweep \
      --artifact "$artifact" --data-dir "$DATA" --limit 16 \
      --embedding-device cpu \
      --out "$ANGULAR_DIR/sweep.angular_steering.$variant.json" \
      --ckpt-dir "$ROOT/runs/checkpoints/s3_sweep_angular_steering_$variant"
}

angular_infer() {
  local gpu="$1" variant="$2" artifact="$3"
  local chosen="$ANGULAR_DIR/chosen.angular_steering.$variant.json"
  local -a settings=(
    HARNESS_ANGULAR_STEERING_VARIANT="$variant"
    HARNESS_ANGULAR_STEERING_ARTIFACT="$artifact"
  )
  # The dev sweep may find no point that is non-inferior to the base model.
  # In that case retain the historical descriptive fallback, explicitly marked
  # by the transfer metadata as unselected.
  if [[ ! -f "$chosen" ]]; then
    settings+=(
      HARNESS_ANGULAR_STEERING_ANGLE=180
      HARNESS_ANGULAR_STEERING_ADAPTIVE=false
    )
  fi
  infer_pair "$gpu" angular_steering "$variant" "angular_grid_$variant" \
    "${settings[@]}"
}

angular_queue() {
  local gpu="$1" variant="$2"
  local artifact="$ANGULAR_DIR/angular_steering.$variant.pt"
  if [[ "$variant" != "target_lm_paired" ]]; then
    run_job "angular_${variant}_fit" \
      fit_angular "$gpu" "$variant" "$artifact" || return
    run_job "angular_${variant}_sweep" \
      sweep_angular "$gpu" "$variant" "$artifact" || return
  fi
  angular_infer "$gpu" "$variant" "$artifact"
}

residual_queue() {
  local gpu="$1"
  shift
  local variant ckpt
  for variant in "$@"; do
    ckpt="$ROOT/runs/checkpoints/s3_residual_prompt_$variant/best"
    infer_pair "$gpu" residual_prompt "$variant" "residual_grid_$variant" \
      HARNESS_RESIDUAL_PROMPT_ADAPTER="$ckpt" || return
  done
}

train_spot_source() {
  local gpu="$1"
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src:scripts/cluster" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u src/transfer_eval/methods/soft_prompt/train.py \
      --variant target_lm --n-virtual-tokens 32 --lr 0.01 --init text \
      --epochs 20 --patience 4 --grad-accum 8 --max-length 768 \
      --save-every 50 --seed 0 --data-dir "$SPOT_SOURCE" \
      --ckpt-dir "$ROOT/runs/checkpoints/s3_spot_source_linkedin_target_lm"
}

train_spot_target() {
  local gpu="$1" variant="$2"
  local source="$ROOT/runs/checkpoints/s3_spot_source_linkedin_target_lm/best"
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src:scripts/cluster" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u src/transfer_eval/methods/soft_prompt/train.py \
      --variant "$variant" --n-virtual-tokens 32 --lr 0.01 --init text \
      --epochs 20 --patience 4 --grad-accum 8 --max-length 768 \
      --save-every 50 --seed 0 --data-dir "$TRAIN" \
      --initial-prompt "$source" \
      --ckpt-dir "$ROOT/runs/checkpoints/s3_spot_$variant"
}

spot_target_queue() {
  local gpu="$1" variant="$2"
  local ckpt="$ROOT/runs/checkpoints/s3_spot_$variant"
  run_job "spot_${variant}_train" train_spot_target "$gpu" "$variant" || return
  if [[ ! -f "$ckpt/best/adapter_model.safetensors" && \
        ! -f "$ckpt/best/adapter_model.bin" ]]; then
    echo "$(date -Is) FAIL(no learned weights) spot_${variant}_inference" \
      > "$STATUS_DIR/spot_${variant}_inference.failed"
    return 1
  fi
  infer_pair "$gpu" soft_prompt "$variant" "spot_grid_$variant" \
    HARNESS_SOFT_PROMPT_DIR="$ckpt/best"
}

spot_queue() {
  run_job spot_source_linkedin_train train_spot_source 5 || return
  local source="$ROOT/runs/checkpoints/s3_spot_source_linkedin_target_lm/best"
  if [[ ! -f "$source/adapter_model.safetensors" && \
        ! -f "$source/adapter_model.bin" ]]; then
    echo "$(date -Is) FAIL(no learned weights) spot_source_linkedin_train" \
      > "$STATUS_DIR/spot_source_linkedin_train.failed"
    return 1
  fi
  spot_target_queue 5 target_lm &
  local p0=$!
  spot_target_queue 6 target_lm_paired &
  local p1=$!
  spot_target_queue 7 target_lm_aspect &
  local p2=$!
  local failed=0
  wait "$p0" || failed=1
  wait "$p1" || failed=1
  wait "$p2" || failed=1
  return "$failed"
}

evaluate_all() {
  local -a core=(
    identity shuffle_control target_sample
    lora_grid_retrained_target_lm_source_free_n4
    lora_grid_retrained_target_lm_source_n4
    lora_grid_retrained_target_lm_paired_source_free_n4
    lora_grid_retrained_target_lm_paired_source_n4
    lora_grid_retrained_target_lm_aspect_aspect_only_n4
    lora_grid_retrained_target_lm_aspect_aspect_source_n4
    loreft_target_lm_source_free_n4 loreft_target_lm_n4
    loreft_core_target_lm_paired_source_free_n4 loreft_target_lm_paired_legacy_n4
    loreft_core_target_lm_aspect_aspect_only_n4 loreft_core_target_lm_aspect_aspect_source_n4
    soft_prompt_grid_retrained_target_lm_source_free_n4
    soft_prompt_grid_retrained_target_lm_source_n4
    soft_prompt_grid_retrained_target_lm_paired_source_free_n4
    soft_prompt_grid_retrained_target_lm_paired_source_n4
    soft_prompt_grid_retrained_target_lm_aspect_aspect_only_n4
    soft_prompt_grid_retrained_target_lm_aspect_aspect_source_n4
    steering_core_target_lm_source_free_n4 steering_steer_target_lm
    steering_core_target_lm_paired_source_free_n4 steering_steer_target_lm_paired
    steering_core_target_lm_aspect_aspect_only_n4
    steering_core_target_lm_aspect_aspect_source_n4
  )
  local -a extended=()
  local method variant
  for method in angular_steering residual_prompt soft_prompt; do
    for variant in target_lm target_lm_paired; do
      if [[ "$method" == "angular_steering" ]]; then
        extended+=("${method}_angular_grid_${variant}_source_free_n4")
        extended+=("${method}_angular_grid_${variant}_source_n4")
      elif [[ "$method" == "residual_prompt" ]]; then
        extended+=("${method}_residual_grid_${variant}_source_free_n4")
        extended+=("${method}_residual_grid_${variant}_source_n4")
      else
        extended+=("${method}_spot_grid_${variant}_source_free_n4")
        extended+=("${method}_spot_grid_${variant}_source_n4")
      fi
    done
  done
  extended+=(
    angular_steering_angular_grid_target_lm_aspect_aspect_only_n4
    angular_steering_angular_grid_target_lm_aspect_aspect_source_n4
    residual_prompt_residual_grid_target_lm_aspect_aspect_only_n4
    residual_prompt_residual_grid_target_lm_aspect_aspect_source_n4
    soft_prompt_spot_grid_target_lm_aspect_aspect_only_n4
    soft_prompt_spot_grid_target_lm_aspect_aspect_source_n4
  )
  env CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src \
    "$PY" -u -m transfer_eval.cli \
      --data-dir "$DATA" --run-dir "$RUN" evaluate --split heldout \
      --fn "${core[@]}" "${extended[@]}" \
      --metrics semantic trm \
      --embedding-model google/embeddinggemma-300m --embedding-dim 512 \
      --report-tag extended-methods-embeddinggemma-300m-d512
}

case "${1:-all}" in
  all)
    run_job spot_source_data \
      env PYTHONPATH=src "$PY" scripts/build_spot_source_training.py \
        --data-dir "$DATA" --out-dir "$SPOT_SOURCE" || exit $?
    angular_queue 0 target_lm & p0=$!
    angular_queue 1 target_lm_aspect & p1=$!
    angular_queue 2 target_lm_paired & p2=$!
    residual_queue 3 target_lm target_lm_paired & p3=$!
    residual_queue 4 target_lm_aspect & p4=$!
    spot_queue & p5=$!
    failed=0
    for pid in "$p0" "$p1" "$p2" "$p3" "$p4" "$p5"; do
      wait "$pid" || failed=1
    done
    if [[ "$failed" -ne 0 ]]; then
      exit 1
    fi
    run_job extended_methods_evaluate evaluate_all
    ;;
  evaluate)
    run_job extended_methods_evaluate evaluate_all
    ;;
  spot_targets)
    spot_target_queue 5 target_lm & p0=$!
    spot_target_queue 6 target_lm_paired & p1=$!
    spot_target_queue 7 target_lm_aspect & p2=$!
    failed=0
    for pid in "$p0" "$p1" "$p2"; do
      wait "$pid" || failed=1
    done
    exit "$failed"
    ;;
  *)
    echo "usage: $0 [all|evaluate|spot_targets]" >&2
    exit 2
    ;;
esac
