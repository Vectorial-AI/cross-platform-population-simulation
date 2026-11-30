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

VARIANT=${1:?usage: slurm_v3_loreft.sh VARIANT [extra train arguments]}
shift
ROOT=/path/to/project/transfer-eval
cd "$ROOT"
mkdir -p runs/slurm "runs/checkpoints/v3-loreft-$VARIANT"

export HF_HOME=/path/to/user/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT/src:$ROOT/scripts/cluster"
export HARNESS_CKPT_DIR="$ROOT/runs/checkpoints/v3-loreft-$VARIANT"

exec "$ROOT/.venv/bin/python" -u src/transfer_eval/methods/loreft/train.py \
  --variant "$VARIANT" \
  --data-dir "$ROOT/data_v3/training" \
  --epochs 1 \
  --patience 1 \
  --save-every 500 \
  "$@"
