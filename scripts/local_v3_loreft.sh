#!/usr/bin/env bash
# Run the complete V3 LoReFT study on three local GPUs.

set -euo pipefail

ROOT=/path/to/project/transfer-eval
LOG_DIR="$ROOT/runs/local-v3-loreft"
VARIANTS=(target_lm target_lm_paired target_lm_trait)
GPUS=(0 1 2)

cd "$ROOT"
mkdir -p "$LOG_DIR"

run_parallel_stage() {
  local stage=$1
  local script=$2
  local -a pids=()
  local index variant gpu

  for index in "${!VARIANTS[@]}"; do
    variant=${VARIANTS[$index]}
    gpu=${GPUS[$index]}
    echo "$(date --iso-8601=seconds) starting $stage $variant on GPU $gpu"
    (
      export CUDA_VISIBLE_DEVICES="$gpu"
      exec bash "$script" "$variant"
    ) >"$LOG_DIR/$stage-$variant.log" 2>&1 &
    pids+=("$!")
  done

  local failed=0
  for index in "${!pids[@]}"; do
    variant=${VARIANTS[$index]}
    if wait "${pids[$index]}"; then
      echo "$(date --iso-8601=seconds) completed $stage $variant"
    else
      echo "$(date --iso-8601=seconds) FAILED $stage $variant; see $LOG_DIR/$stage-$variant.log" >&2
      failed=1
    fi
  done
  return "$failed"
}

echo "$(date --iso-8601=seconds) local V3 LoReFT pipeline started"
run_parallel_stage train "$ROOT/scripts/cluster/slurm_v3_loreft.sh"
run_parallel_stage generate "$ROOT/scripts/cluster/slurm_v3_loreft_generate.sh"

echo "$(date --iso-8601=seconds) starting evaluation and plot"
bash "$ROOT/scripts/cluster/slurm_v3_loreft_evaluate.sh" \
  >"$LOG_DIR/evaluate.log" 2>&1
echo "$(date --iso-8601=seconds) local V3 LoReFT pipeline completed"
