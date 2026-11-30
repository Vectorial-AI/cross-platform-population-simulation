#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:A100-SXM4-80GB:1
#SBATCH --time=3-00:00:00
#SBATCH --output=runs/slurm/%x-%j.log

set -euo pipefail
VARIANT=${1:?usage: slurm_v3_loreft_generate.sh VARIANT}
ROOT=/path/to/project/transfer-eval
cd "$ROOT"
mkdir -p runs/slurm runs/v3-loreft
export HF_HOME=/path/to/user/.cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT/src:$ROOT/scripts/cluster"
export HARNESS_LOREFT_ADAPTER="$ROOT/runs/checkpoints/v3-loreft-$VARIANT/best"
export HARNESS_LORA_N_SAMPLES=4 HARNESS_LORA_BATCH=4
if [ "$VARIANT" = target_lm_trait ]; then
  export HARNESS_INFERENCE_MODE=trait_source
  export HARNESS_TRAIT_PROFILE_FILE="$ROOT/data_v3/training/trait_profiles.json"
else
  export HARNESS_INFERENCE_MODE=source
fi
exec "$ROOT/.venv/bin/python" -u -m transfer_eval.cli \
  --data-dir "$ROOT/data_v3/harness" --run-dir "$ROOT/runs/v3-loreft" \
  transfer --fn loreft --split heldout --n-samples 4 --tag "$VARIANT"
