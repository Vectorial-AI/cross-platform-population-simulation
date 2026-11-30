#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=3-00:00:00
#SBATCH --output=runs/slurm/%x-%j.log

set -euo pipefail
ROOT=/path/to/project/transfer-eval
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
"$ROOT/.venv/bin/python" -u -m transfer_eval.cli \
  --data-dir "$ROOT/data_v3/harness" --run-dir "$ROOT/runs/v3-loreft" \
  evaluate --split heldout \
  --fn loreft_target_lm loreft_target_lm_paired loreft_target_lm_trait \
  --metrics semantic trm degeneracy
exec "$ROOT/.venv/bin/python" scripts/plot_v3_loreft_trm_source_cosine.py
