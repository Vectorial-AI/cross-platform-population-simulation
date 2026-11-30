# Angular Steering

This implementation follows [Vu and Nguyen, *Angular Steering: Behavior Control
via Rotation in Activation Space*](https://arxiv.org/abs/2510.26243).

## What is fitted

The fitter reads authentic posts from `data/posts.train.jsonl` only. At both
normalization points in every Llama block, it records the final completion-token
activation and forms a LinkedIn-minus-Reddit difference of means. The
source-minus-target orientation makes positive projection mean “source-like” for
the adaptive mask.

Following the paper, the candidate direction with the greatest mean cosine to
the other candidates becomes the first plane axis. PC0 of the candidate
directions supplies the second axis, which is made orthogonal with Gram-Schmidt.
The final pre-MLP candidate is omitted by default because the paper treats that
late spike as filtering immediately before token generation.

The artifact stores both axes, every candidate direction, all intervention
sites, class counts, the selected candidate, the PCA diagnostic, model identity,
quantization, conditioning variant, and fit settings.

## Intervention

At inference, the component of each normalized token activation in the fitted
2D plane is rotated to a target angle. Its magnitude and every component outside
the plane are preserved. Adaptive mode changes only tokens with positive
projection on the LinkedIn-minus-Reddit feature axis. Steering runs after the
normalizations immediately before Attention and the MLP in every block, as in
the paper.

## Fit commands

Run each conditioning separately. These are GPU jobs and are shown for the user
to launch; the test suite never executes them.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m transfer_eval.methods.angular_steering.fit \
  --variant target_lm

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m transfer_eval.methods.angular_steering.fit \
  --variant target_lm_paired

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m transfer_eval.methods.angular_steering.fit \
  --variant target_lm_aspect
```

The defaults match the local study constant: Llama 3.1 8B Instruct, 4-bit NF4,
double quantization, bf16 compute, and maximum length 768.

## Inference

The angle is a study hyperparameter and must be chosen on the development split.
The 180-degree fallback is only a geometric starting point, not a result.

```bash
HARNESS_ANGULAR_STEERING_VARIANT=target_lm_paired \
HARNESS_ANGULAR_STEERING_ANGLE=180 \
HARNESS_ANGULAR_STEERING_ADAPTIVE=true \
CUDA_VISIBLE_DEVICES=0 \
.venv/bin/transfer-eval transfer \
  --fn angular_steering --split heldout --n-samples 4 \
  --run-dir runs/angular-study3
```

An explicit artifact can be supplied through
`HARNESS_ANGULAR_STEERING_ARTIFACT`. A selected configuration may instead be
stored beside the artifact as `chosen.angular_steering.<variant>.json`:

```json
{"angle_degrees": 180, "adaptive": true}
```

The run description records whether that development-selected file was present.
