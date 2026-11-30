# Advanced soft-prompt methods

This directory implements three prompt-tuning variants over the same frozen
`meta-llama/Llama-3.1-8B-Instruct` base and the same completion-only objective
as `methods/soft_prompt`. They use native PyTorch and do not require `peft`.

| Method | Learned mechanism | Inference behavior |
|---|---|---|
| Residual Prompt Tuning | A short soft prompt is passed through a two-layer bottleneck MLP and added back to itself during training. | The projected prompt is saved and the MLP is discarded, so inference is ordinary soft prompting. |
| DePT | A short soft prompt plus a low-rank `position × rank × embedding` offset table. | Each conditioning-token embedding receives the offset learned for its position. |
| ADePT | A short soft prompt plus a token-shared low-rank feed-forward network. | Each conditioning-token embedding receives an offset computed from that token's own embedding. |

The methods follow [Residual Prompt Tuning](https://aclanthology.org/2023.findings-acl.421/),
[DePT](https://openreview.net/forum?id=KjegfPGRde), and
[ADePT](https://openreview.net/forum?id=fswihJIYbd). The published evaluations
primarily use classification-style tasks. For this causal-LM adaptation,
DePT and ADePT offsets are applied to conditioning tokens only. Applying them
to known completion tokens during training would introduce an operation that
is unavailable when those tokens are generated autoregressively.

## Initial configuration

- 16 virtual tokens for all three methods (half the current 32-token vanilla prompt).
- rank 8 and offset alpha 8 for DePT/ADePT.
- residual bottleneck 64 for Residual Prompt Tuning.
- prompt learning rate `1e-2`; auxiliary-network learning rate `1e-3`.
- 4-bit NF4, batch size 1, maximum real-token sequence length 768, gradient
  accumulation 8, and early stopping on dev completion NLL.

These are starting points, not paper results. The first controlled sweep should
hold the training variant fixed at `target_lm_paired` and compare dev NLL for:

- virtual tokens: `8, 16, 32`
- rank (DePT/ADePT): `4, 8, 16`
- auxiliary learning rate: `1e-4, 1e-3, 5e-3`

Select configurations on dev NLL only, then evaluate each selected method on
the heldout split. After that, train the selected configuration on all three
variants (`target_lm`, `target_lm_paired`, `target_lm_aspect`) as required by
the study design.

## Training

Run from the repository root, substituting an actually free GPU:

```bash
CUDA_VISIBLE_DEVICES=<GPU> \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src:scripts/cluster \
.venv/bin/python -m transfer_eval.methods.advanced_prompt.train \
  --method adept_prompt \
  --variant target_lm_paired \
  --n-virtual-tokens 16 \
  --rank 8 \
  --offset-alpha 8 \
  --prompt-lr 1e-2 \
  --auxiliary-lr 1e-3
```

Change `--method` to `dept_prompt` or `residual_prompt`. The latter ignores
`--rank` and uses `--residual-bottleneck 64`.

## Inference

```bash
CUDA_VISIBLE_DEVICES=<GPU> \
PYTHONPATH=src \
HARNESS_ADEPT_PROMPT_ADAPTER=runs/checkpoints/adept_prompt_target_lm_paired/best \
.venv/bin/python -m transfer_eval.cli transfer \
  --fn adept_prompt --split heldout --n-samples 4
```

The equivalent variables are `HARNESS_DEPT_PROMPT_ADAPTER` and
`HARNESS_RESIDUAL_PROMPT_ADAPTER`.
