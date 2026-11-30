# Dynamically Scaled Activation Steering

This directory implements the post-hoc DSAS algorithm from Ferrando et al.,
*[Dynamically Scaled Activation Steering](https://arxiv.org/abs/2512.03661)*,
on top of this harness's existing contrastive activation addition (CAA)
steering vectors.

For activation `t` at hidden-state layer `l`, ordinary CAA applies a constant
shift `delta_l`. DSAS trains a layer-wise source detector

```
h_l(t) = sigmoid(theta_l^T (t - center_l) + bias_l)
```

and changes the intervention to

```
T_DSAS,l(t) = t + h_l(t) delta_l
```

This is equation 3.4 of the paper specialized to additive steering. The global
CAA strength lambda is already included in `delta_l`. The gate is evaluated
separately for every prompt and generated token.

## Project mapping

- Source class (`y=1`): authentic train-split LinkedIn posts.
- Control class (`y=0`): authentic train-split Reddit posts.
- Steering transform: the existing Reddit-minus-LinkedIn CAA vector.

Reddit is both the desired side of the CAA contrast and the control class for
the gate. Thus, a LinkedIn-like activation should receive a strong Redditward
shift, while an activation that already looks Reddit-like should receive little.

The paper first mean-pools each training sequence, projects those vectors onto
five PCA components, and trains a logistic regressor. This implementation does
the same at every configured hidden-state layer, uses five-fold stratified
cross-validation, and disables layers below `--threshold` (default 0.75). The
PCA basis and logistic coefficient are folded into one hidden-width `theta`, so
inference needs one dot product and sigmoid per token and layer.

The base model remains frozen. Training consists of activation extraction and
small CPU logistic regressions; it does not backpropagate through Llama and does
not use PEFT. The model is still loaded in 4-bit NF4 so its activation space
matches every local method in the study.

## Train

For the paired variant on the current Study 3 data, after GPU 4 is free:

```bash
CUDA_VISIBLE_DEVICES=4 \
PYTHONPATH="$PWD/src" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -m transfer_eval.methods.dsas.train \
  --variant target_lm_paired \
  --data-dir data/study3 \
  --steering-artifact runs/study3/steering/steering.target_lm_paired.pt \
  --out runs/study3/dsas/dsas.target_lm_paired.pt \
  --ckpt-dir runs/checkpoints/s3_dsas_target_lm_paired
```

Relaunching the identical command resumes activation extraction. A checkpoint
whose data, steering artifact, precision, maximum length, or variant differs is
rejected. A full fit also refuses to write an artifact unless its source and
control counts exactly match the underlying CAA artifact, preventing the gate
and direction from silently using different training pools. `--limit` is for
smoke tests only and is recorded in the artifact.

The implementation accepts all three required variants. Each must use the
matching steering artifact:

```bash
for variant in target_lm target_lm_paired target_lm_aspect; do
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH="$PWD/src" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m transfer_eval.methods.dsas.train \
    --variant "$variant" \
    --data-dir data/study3 \
    --steering-artifact "runs/study3/steering/steering.$variant.pt" \
    --out "runs/study3/dsas/dsas.$variant.pt" \
    --ckpt-dir "runs/checkpoints/s3_dsas_$variant"
done
```

## Generate

The current paired artifact retained layers 12, 31, and 32 at the fitted 0.75
classifier-accuracy threshold. Alpha 0.5 comes from the paired unconditional
steering validation run; it is an initial setting, not a DSAS-specific optimum.
A DSAS Pareto sweep should select the final layer set and strength on validation
before reporting heldout results. Requesting only disabled layers fails rather
than silently producing an unsteered base-model column.

```bash
CUDA_VISIBLE_DEVICES=4 \
PYTHONPATH="$PWD/src" \
HARNESS_DSAS_VARIANT=target_lm_paired \
HARNESS_DSAS_ARTIFACT="$PWD/runs/study3/dsas/dsas.target_lm_paired.pt" \
HARNESS_DSAS_LAYERS=12,31,32 \
HARNESS_DSAS_ALPHA=0.5 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -m transfer_eval.cli \
  --data-dir data/study3 --run-dir runs/study3 \
  transfer --fn dsas --split heldout --n-samples 4 \
  --tag target_lm_paired_n4
```

The artifact embeds the steering tensors it uses and records the source
steering artifact's SHA-256, the exact train-data hashes, gate accuracies, class
strength means, quantization, and all fitting parameters.
