"""Fit CAA + Dynamically Scaled Activation Steering on authentic train posts.

This is the post-hoc DSAS algorithm from Ferrando et al. (arXiv:2512.03661),
specialized to the harness's existing CAA steering transform.  For every layer:

1. mean-pool each train post's completion-token activations;
2. fit a five-component PCA projection over LinkedIn and Reddit activations;
3. fit a logistic regressor with LinkedIn=1 and Reddit=0;
4. fold the PCA and logistic weights into one hidden-width vector; and
5. retain the gate only when its cross-validated accuracy clears ``--threshold``.

The resulting standalone artifact embeds the exact steering vectors it scales.
The base model stays frozen; fitting requires forward passes but no backprop.
Only posts from ``posts.train.jsonl`` are read.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "cluster"))

from transfer_eval.config import DEFAULT_DATA_DIR, PROJECT_ROOT  # noqa: E402
from transfer_eval.data.build_training import read_posts, render_prompt  # noqa: E402
from transfer_eval.methods.lora.prompting import wrap_prompt  # noqa: E402
from transfer_eval.methods.steering.runtime import (  # noqa: E402
    file_sha256,
    parse_layers,
)
from transfer_eval.methods.steering.runtime import (  # noqa: E402
    load_artifact as load_steering_artifact,
)

from .runtime import ARTIFACT_FORMAT, METHOD  # noqa: E402

log = logging.getLogger("train_dsas")

PAPER = "https://arxiv.org/abs/2512.03661"
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_aspect")
ASPECT_HEADER = "--- emphasise these aspects ---"
SOURCE_PLATFORM = "linkedin"
TARGET_PLATFORM = "reddit"


def _paired_post_ids(posts) -> dict[str, str]:
    """Retrieve the most similar opposite-platform train post within each cell."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    pairs: dict[str, str] = {}
    by_cell: dict[str, list] = defaultdict(list)
    for post in posts:
        by_cell[post.cell_id].append(post)
    for cell_posts in by_cell.values():
        ordered = sorted(cell_posts, key=lambda post: post.post_id)
        if len({post.platform for post in ordered}) < 2:
            continue
        matrix = TfidfVectorizer(sublinear_tf=True).fit_transform(
            [post.text for post in ordered]
        )
        for i, post in enumerate(ordered):
            candidates = [
                j for j, other in enumerate(ordered) if other.platform != post.platform
            ]
            if not candidates:
                continue
            similarities = matrix[candidates] @ matrix[i].T
            scores = similarities.toarray().ravel()
            # ``candidates`` follows post_id order, so argmax ties are stable.
            best = candidates[int(scores.argmax())]
            pairs[post.post_id] = ordered[best].post_id
    return pairs


def _read_aspects(path: Path) -> dict[str, list[tuple[str, float]]]:
    """Read non-zero per-post aspect scores from the shipped wide CSV."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is required for target_lm_aspect")
    result: dict[str, list[tuple[str, float]]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            aspects = []
            for name, raw in row.items():
                if name in {"post_id", "platform", "final_topic"} or not raw:
                    continue
                try:
                    score = float(raw)
                except ValueError:
                    continue
                if score > 0:
                    aspects.append((name, score))
            if aspects:
                result[row["post_id"]] = sorted(aspects, key=lambda item: (-item[1], item[0]))
    return result


def _aspect_prompt(post, aspects: list[tuple[str, float]]) -> str:
    lines = "\n".join(f"- {name} ({score:g})" for name, score in aspects)
    return (
        f"Audience: {post.room.replace('_', ' ')}\n"
        f"Domain: {post.domain}\n"
        f"Topic: {post.topic.replace('_', ' ')}\n"
        f"Platform: {post.platform.title()}\n"
        f"{ASPECT_HEADER}\n{lines}\n--- end aspects ---\n"
        f"Write a {post.platform.title()} post from this audience about this topic.\n"
    )


def build_examples(
    data_dir: Path, variant: str, aspect_file: Path
) -> tuple[list[dict], dict]:
    """Build deterministic source/control examples from train only."""
    posts = read_posts(data_dir, splits=("train",))
    if any(post.split != "train" for post in posts):
        raise RuntimeError("posts.train.jsonl contains a non-train record")
    unsupported = sorted(
        {post.platform for post in posts} - {SOURCE_PLATFORM, TARGET_PLATFORM}
    )
    if unsupported:
        raise ValueError(f"unsupported platforms in train data: {unsupported}")

    by_id = {post.post_id: post for post in posts}
    pairs = _paired_post_ids(posts) if variant == "target_lm_paired" else {}
    aspects = _read_aspects(aspect_file) if variant == "target_lm_aspect" else {}
    dropped = Counter()
    examples = []
    for post in sorted(posts, key=lambda item: item.post_id):
        if variant == "target_lm_paired":
            paired = by_id.get(pairs.get(post.post_id, ""))
            if paired is None:
                dropped["no_opposite_platform_post_in_cell"] += 1
                continue
            prompt = render_prompt(
                room=post.room,
                topic=post.topic,
                domain=post.domain,
                target_platform=post.platform,
                source_text=paired.text,
                source_platform=paired.platform,
            )
        elif variant == "target_lm_aspect":
            selected = aspects.get(post.post_id)
            if not selected:
                dropped["no_aspects"] += 1
                continue
            prompt = _aspect_prompt(post, selected)
        else:
            prompt = render_prompt(
                room=post.room,
                topic=post.topic,
                domain=post.domain,
                target_platform=post.platform,
            )
        examples.append(
            {
                "post_id": post.post_id,
                "platform": post.platform,
                "prompt": prompt,
                "completion": post.text,
            }
        )
    return examples, {
        "splits_read": ["train"],
        "n_examples": len(examples),
        "n_source": sum(e["platform"] == SOURCE_PLATFORM for e in examples),
        "n_control": sum(e["platform"] == TARGET_PLATFORM for e in examples),
        "source_label": SOURCE_PLATFORM,
        "control_label": TARGET_PLATFORM,
        "dropped": dict(dropped),
    }


def pooled_activations(model, tokenizer, prompt: str, completion: str, max_length: int):
    """Mean-pool each hidden state over completion tokens, as in DSAS Eq. 3.1."""
    import torch

    prompt_ids = tokenizer(
        wrap_prompt(tokenizer, prompt), add_special_tokens=True
    ).input_ids
    completion_ids = tokenizer(completion, add_special_tokens=False).input_ids
    input_ids = (prompt_ids + completion_ids)[:max_length]
    start = len(prompt_ids)
    if start >= len(input_ids):
        return None
    tensor = torch.tensor([input_ids], device=model.device)
    with torch.no_grad():
        output = model(input_ids=tensor, output_hidden_states=True, use_cache=False)
    return torch.stack(output.hidden_states, dim=0)[:, 0, start:, :].float().mean(dim=1).cpu()


class ActivationState:
    """Crash-resumable collection of one pooled activation tensor per post."""

    def __init__(self, extraction_config: dict | None = None):
        self.index = 0
        self.extraction_config = dict(extraction_config or {})
        self.activations = []
        self.labels: list[int] = []
        self.post_ids: list[str] = []
        self.skipped: Counter = Counter()

    def add(self, post_id: str, platform: str, activations) -> None:
        self.activations.append(activations.to(dtype=activations.dtype, device="cpu"))
        self.labels.append(1 if platform == SOURCE_PLATFORM else 0)
        self.post_ids.append(post_id)

    def payload(self) -> dict:
        return {
            "index": self.index,
            "extraction_config": self.extraction_config,
            "activations": self.activations,
            "labels": self.labels,
            "post_ids": self.post_ids,
            "skipped": dict(self.skipped),
        }

    def restore(self, payload: dict) -> None:
        if payload.get("extraction_config") != self.extraction_config:
            raise ValueError("checkpoint belongs to a different DSAS extraction configuration")
        self.index = int(payload["index"])
        self.activations = list(payload["activations"])
        self.labels = [int(value) for value in payload["labels"]]
        self.post_ids = list(payload["post_ids"])
        self.skipped = Counter(payload.get("skipped", {}))


def fit_gate(
    activations,
    labels,
    *,
    pca_dim: int,
    cv_folds: int,
    seed: int,
    max_iter: int,
) -> dict:
    """Fit one paper-style PCA logistic gate and fold it to hidden width."""
    import numpy as np
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    x = np.asarray(activations, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=2)
    n_splits = min(int(cv_folds), int(counts.min()))
    if n_splits < 2:
        raise ValueError(f"DSAS needs at least two examples per class, got {counts.tolist()}")
    n_components = min(int(pca_dim), x.shape[0] - 1, x.shape[1])
    if n_components < 1:
        raise ValueError("PCA dimension resolved to zero")

    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(x)
    classifier = LogisticRegression(max_iter=max_iter, random_state=seed, solver="lbfgs")
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = cross_val_score(classifier, projected, y, cv=folds, scoring="accuracy")
    classifier.fit(projected, y)

    theta = pca.components_.T @ classifier.coef_[0]
    logits = projected @ classifier.coef_[0] + classifier.intercept_[0]
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return {
        "theta": torch.from_numpy(theta.astype(np.float32, copy=False)),
        "center": torch.from_numpy(pca.mean_.astype(np.float32, copy=False)),
        "bias": float(classifier.intercept_[0]),
        "cv_accuracy": float(scores.mean()),
        "cv_accuracy_folds": [float(score) for score in scores],
        "pca_dim": int(n_components),
        "source_strength_mean": float(probabilities[y == 1].mean()),
        "control_strength_mean": float(probabilities[y == 0].mean()),
    }


def _load_model(model_id: str, load_in_4bit: bool, initial_adapter: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if initial_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, initial_adapter, is_trainable=False)
    model.eval()
    return model, tokenizer


def _base_selection(path: Path) -> dict:
    chosen = path.parent / f"chosen.{path.stem}.json"
    if not chosen.exists():
        return {}
    return json.loads(chosen.read_text(encoding="utf-8"))


def build_artifact(state: ActivationState, steering: dict, args, provenance: dict) -> dict:
    import torch

    labels = torch.tensor(state.labels, dtype=torch.int64)
    actual_counts = {
        "n_source": int(labels.sum()),
        "n_target": int((labels == 0).sum()),
    }
    expected_counts = {
        "n_source": int(steering["global"]["n_source"]),
        "n_target": int(steering["global"]["n_target"]),
    }
    if not args.limit and actual_counts != expected_counts:
        raise RuntimeError(
            "DSAS must fit on the same pooled posts as its steering vector: "
            f"got {actual_counts}, steering artifact records {expected_counts}. "
            "Remove the extraction checkpoint and retry after resolving skipped posts."
        )
    configured_layers = (
        tuple(range(1, int(steering["global"]["vector"].shape[0])))
        if args.layers == "all"
        else parse_layers(args.layers)
    )
    invalid = [
        layer
        for layer in configured_layers
        if layer < 1 or layer >= steering["global"]["vector"].shape[0]
    ]
    if invalid:
        raise ValueError(f"DSAS layers out of range: {invalid}")

    gates = {}
    for layer in configured_layers:
        matrix = torch.stack([row[layer] for row in state.activations]).numpy()
        gate = fit_gate(
            matrix,
            labels.numpy(),
            pca_dim=args.pca_dim,
            cv_folds=args.cv_folds,
            seed=args.seed + layer,
            max_iter=args.max_iter,
        )
        gate["enabled"] = gate["cv_accuracy"] >= args.threshold
        gates[layer] = gate
        log.info(
            "layer=%d cv_accuracy=%.4f enabled=%s source_h=%.3f control_h=%.3f",
            layer,
            gate["cv_accuracy"],
            gate["enabled"],
            gate["source_strength_mean"],
            gate["control_strength_mean"],
        )

    copy_keys = ("global", "per_cell", "per_audience", "act_norm", "counts")
    artifact = {
        "format": ARTIFACT_FORMAT,
        "method": METHOD,
        "paper": PAPER,
        "base_model": steering["base_model"],
        "initial_adapter": steering.get("initial_adapter"),
        "variant": steering["variant"],
        "hidden_size": int(steering["hidden_size"]),
        "layers": list(configured_layers),
        "gates": gates,
        **{key: steering.get(key, {} if key != "act_norm" else None) for key in copy_keys},
        "source_platform": SOURCE_PLATFORM,
        "control_platform": TARGET_PLATFORM,
        "steering_transform": "CAA difference of means, residual-norm normalized",
        "steering_artifact": {
            "path": str(args.steering_artifact),
            "sha256": steering["sha256"],
            "selection": _base_selection(Path(args.steering_artifact)),
        },
        "fit_config": {
            "data_dir": str(args.data_dir),
            "variant": args.variant,
            "layers": list(configured_layers),
            "pca_dim": args.pca_dim,
            "cv_folds": args.cv_folds,
            "accuracy_threshold": args.threshold,
            "max_length": args.max_length,
            "load_in_4bit": args.load_in_4bit,
            "seed": args.seed,
            "pooling": "mean over completion tokens, prompt excluded",
            "gate": "sigmoid(theta.T @ (activation - center) + bias)",
            "source_class": SOURCE_PLATFORM,
            "control_class": TARGET_PLATFORM,
        },
        "provenance": {
            **provenance,
            "n_pooled": len(state.activations),
            "n_source_pooled": int(labels.sum()),
            "n_control_pooled": int((labels == 0).sum()),
            "skipped": dict(state.skipped),
            "posts_train_sha256": file_sha256(Path(args.data_dir) / "posts.train.jsonl"),
            "manifest_sha256": file_sha256(Path(args.data_dir) / "manifest.json"),
        },
    }
    return artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="target_lm", choices=VARIANTS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--steering-artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--aspect-file", type=Path, default=PROJECT_ROOT / "data/aspects/aspect_embeddings.csv")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--pca-dim", type=int, default=5)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ckpt-dir", default=os.environ.get("HARNESS_CKPT_DIR", ""))
    parser.add_argument("--load-in-4bit", dest="load_in_4bit", action="store_true", default=True)
    parser.add_argument("--bf16", dest="load_in_4bit", action="store_false")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    if args.pca_dim < 1 or args.cv_folds < 2 or not 0 <= args.threshold <= 1:
        raise ValueError("pca-dim >= 1, cv-folds >= 2, and 0 <= threshold <= 1 are required")

    steering = load_steering_artifact(args.steering_artifact)
    if steering["variant"] != args.variant:
        raise ValueError(
            f"steering artifact variant {steering['variant']!r} does not match {args.variant!r}"
        )
    fit_quantized = steering.get("fit_config", {}).get("load_in_4bit")
    if fit_quantized is not None and bool(fit_quantized) != args.load_in_4bit:
        raise ValueError("DSAS activation precision must match the steering artifact")

    examples, provenance = build_examples(args.data_dir, args.variant, args.aspect_file)
    if args.limit:
        half = max(2, args.limit // 2)
        source = [e for e in examples if e["platform"] == SOURCE_PLATFORM][:half]
        control = [e for e in examples if e["platform"] == TARGET_PLATFORM][:half]
        examples = sorted(source + control, key=lambda item: item["post_id"])
        provenance["limit"] = args.limit
    log.info(
        "variant=%s examples=%d source=%d control=%d steering=%s",
        args.variant,
        len(examples),
        sum(e["platform"] == SOURCE_PLATFORM for e in examples),
        sum(e["platform"] == TARGET_PLATFORM for e in examples),
        args.steering_artifact,
    )

    model, tokenizer = _load_model(
        steering["base_model"], args.load_in_4bit, steering.get("initial_adapter")
    )
    expected_layers = steering["global"]["vector"].shape[0]
    if model.config.num_hidden_layers + 1 != expected_layers:
        raise ValueError("base model and steering artifact disagree on layer count")

    output = args.out or PROJECT_ROOT / "runs/dsas" / f"dsas.{args.variant}.pt"
    checkpoint_dir = Path(args.ckpt_dir) if args.ckpt_dir else (
        PROJECT_ROOT / "runs/checkpoints" / f"dsas-{args.variant}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    from checkpointing import resume_or_start, save_checkpoint

    extraction_config = {
        "variant": args.variant,
        "model": steering["base_model"],
        "initial_adapter": steering.get("initial_adapter"),
        "load_in_4bit": args.load_in_4bit,
        "max_length": args.max_length,
        "steering_sha256": steering["sha256"],
        "posts_train_sha256": file_sha256(args.data_dir / "posts.train.jsonl"),
        "aspect_file_sha256": (
            file_sha256(args.aspect_file) if args.variant == "target_lm_aspect" else None
        ),
        "limit": args.limit or None,
    }
    state = ActivationState(extraction_config)
    start, _ = resume_or_start(checkpoint_dir, restore=lambda ckpt: state.restore(ckpt.payload))
    state.index = start
    log.info("start_step=%d of %d posts", start, len(examples))
    started = time.time()
    for index in range(start, len(examples)):
        example = examples[index]
        try:
            pooled = pooled_activations(
                model,
                tokenizer,
                example["prompt"],
                example["completion"],
                args.max_length,
            )
        except Exception as exc:  # noqa: BLE001 - retain every other fit example
            log.warning("post %s failed: %s", example["post_id"], exc)
            pooled = None
            state.skipped["forward_error"] += 1
        if pooled is None:
            state.skipped["no_completion_tokens"] += 1
        else:
            state.add(example["post_id"], example["platform"], pooled)
        state.index = index + 1
        if state.index % args.save_every == 0 or state.index == len(examples):
            save_checkpoint(
                checkpoint_dir,
                state.index,
                payload=state.payload(),
                meta={"n_pooled": len(state.activations), "elapsed_s": time.time() - started},
                keep_last=1,
            )
            log.info("step %d/%d pooled=%d", state.index, len(examples), len(state.activations))

    artifact = build_artifact(state, steering, args, provenance)
    import torch

    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(artifact, temporary)
    os.replace(temporary, output)
    summary = {
        "format": artifact["format"],
        "method": artifact["method"],
        "paper": artifact["paper"],
        "base_model": artifact["base_model"],
        "variant": artifact["variant"],
        "layers": artifact["layers"],
        "enabled_layers": [
            layer for layer in artifact["layers"] if artifact["gates"][layer]["enabled"]
        ],
        "gate_cv_accuracy": {
            str(layer): artifact["gates"][layer]["cv_accuracy"]
            for layer in artifact["layers"]
        },
        "fit_config": artifact["fit_config"],
        "provenance": artifact["provenance"],
        "steering_artifact": artifact["steering_artifact"],
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    log.info("wrote %s (%.1f MB)", output, output.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
