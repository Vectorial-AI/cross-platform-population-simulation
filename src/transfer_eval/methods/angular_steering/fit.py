"""Fit an Angular Steering plane from authentic train-split posts.

For each Llama block, this records the final completion token after the
normalization immediately before Attention and immediately before the MLP.  A
LinkedIn-minus-Reddit difference of means is computed at every site.  The most
cross-layer-consistent candidate becomes the source-feature axis; PC0 of the
candidate directions supplies the second plane axis, following Vu and Nguyen.

Only ``posts.train.jsonl`` is read.  There is no optimization step: fitting is a
set of forward passes followed by means, cosine similarities, and one SVD.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "cluster"))

from transfer_eval.config import DEFAULT_DATA_DIR  # noqa: E402
from transfer_eval.data.build_training import read_posts, render_prompt  # noqa: E402
from transfer_eval.methods.angular_steering.runtime import (  # noqa: E402
    ARTIFACT_FORMAT,
    PAPER_URL,
    normalized_basis,
)
from transfer_eval.methods.lora.prompting import wrap_prompt  # noqa: E402
from transfer_eval.methods.steering.runtime import decoder_layers  # noqa: E402

log = logging.getLogger("fit_angular_steering")

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_aspect")
SOURCE_PLATFORM = "linkedin"
TARGET_PLATFORM = "reddit"


def _paired_post_ids(posts) -> dict[str, str | None]:
    """Retrieve one deterministic, opposite-platform, same-cell neighbour."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    result: dict[str, str | None] = {}
    cells = sorted({post.cell_id for post in posts})
    for cell_id in cells:
        cell = sorted(
            (post for post in posts if post.cell_id == cell_id),
            key=lambda post: post.post_id,
        )
        for platform in (SOURCE_PLATFORM, TARGET_PLATFORM):
            queries = [post for post in cell if post.platform == platform]
            choices = [post for post in cell if post.platform != platform]
            if not choices:
                result.update({post.post_id: None for post in queries})
                continue
            texts = [post.text for post in choices] + [post.text for post in queries]
            matrix = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
            scores = matrix[len(choices) :] @ matrix[: len(choices)].T
            for row, post in enumerate(queries):
                best = int(scores.getrow(row).toarray().argmax())
                result[post.post_id] = choices[best].post_id
    return result


def _read_aspects(path: Path) -> dict[str, list[tuple[str, float]]]:
    """Read positive aspect scores in stable CSV column order."""
    import pandas as pd

    frame = pd.read_csv(path)
    metadata = {"post_id", "platform", "final_topic"}
    aspect_columns = [column for column in frame.columns if column not in metadata]
    output = {}
    for _index, values in frame.iterrows():
        aspects = []
        for column in aspect_columns:
            value = values.get(column)
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if score > 0:
                aspects.append((column, score))
        output[str(values["post_id"])] = aspects
    return output


def _aspect_prompt(post, aspects: list[tuple[str, float]]) -> str:
    base = render_prompt(
        room=post.room,
        topic=post.topic,
        domain=post.domain,
        target_platform=post.platform,
    )
    marker = f"Write a {post.platform.title()} post"
    block = "--- emphasise these aspects ---\n" + "".join(
        f"- {name} ({score:.1f})\n" for name, score in aspects
    ) + "--- end aspects ---\n"
    return base.replace(marker, block + marker, 1)


def build_examples(data_dir: Path, variant: str) -> tuple[list[dict], dict]:
    """Build symmetric source/target examples using train-split records only."""
    posts = read_posts(data_dir, splits=("train",))
    off_split = [post.post_id for post in posts if post.split != "train"]
    if off_split:
        raise RuntimeError("posts.train.jsonl contains non-train records; refusing to fit")
    by_id = {post.post_id: post for post in posts}
    pairs = _paired_post_ids(posts) if variant == "target_lm_paired" else {}
    aspects = (
        _read_aspects(data_dir / "aspects" / "aspect_embeddings.csv")
        if variant == "target_lm_aspect"
        else {}
    )
    examples = []
    dropped = defaultdict(int)
    for post in sorted(posts, key=lambda item: item.post_id):
        if post.platform not in {SOURCE_PLATFORM, TARGET_PLATFORM}:
            dropped["unsupported_platform"] += 1
            continue
        if variant == "target_lm_aspect":
            post_aspects = aspects.get(post.post_id) or []
            if not post_aspects:
                dropped["no_aspects"] += 1
                continue
            prompt = _aspect_prompt(post, post_aspects)
        elif variant == "target_lm_paired":
            paired = by_id.get(pairs.get(post.post_id))
            if paired is None:
                dropped["no_pair"] += 1
            prompt = render_prompt(
                room=post.room,
                topic=post.topic,
                domain=post.domain,
                target_platform=post.platform,
                source_text=paired.text if paired else None,
                source_platform=paired.platform if paired else SOURCE_PLATFORM,
            )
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
        "n_examples": len(examples),
        "n_source": sum(e["platform"] == SOURCE_PLATFORM for e in examples),
        "n_target": sum(e["platform"] == TARGET_PLATFORM for e in examples),
        "dropped": dict(dropped),
        "splits_read": ["train"],
    }


def load_model(model_id: str, load_in_4bit: bool, initial_adapter: str | None = None):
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

        adapter = Path(initial_adapter)
        if not (adapter / "adapter_config.json").exists():
            raise FileNotFoundError(f"initial adapter {adapter} has no adapter_config.json")
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    return model, tokenizer


class State:
    """Checkpointable sums of final-token activations at all norm sites."""

    def __init__(self, n_sites: int, hidden_size: int):
        import torch

        self.index = 0
        self.n_sites = n_sites
        self.hidden_size = hidden_size
        self.sums = {
            SOURCE_PLATFORM: torch.zeros(n_sites, hidden_size, dtype=torch.float64),
            TARGET_PLATFORM: torch.zeros(n_sites, hidden_size, dtype=torch.float64),
        }
        self.counts = {SOURCE_PLATFORM: 0, TARGET_PLATFORM: 0}
        self.skipped: dict[str, int] = defaultdict(int)

    def add(self, platform: str, activations) -> None:
        self.sums[platform] += activations
        self.counts[platform] += 1

    def payload(self) -> dict:
        return {
            "index": self.index,
            "n_sites": self.n_sites,
            "hidden_size": self.hidden_size,
            "sums": self.sums,
            "counts": self.counts,
            "skipped": dict(self.skipped),
        }

    def restore(self, payload: dict) -> None:
        self.index = int(payload["index"])
        self.n_sites = int(payload["n_sites"])
        self.hidden_size = int(payload["hidden_size"])
        self.sums = payload["sums"]
        self.counts = dict(payload["counts"])
        self.skipped = defaultdict(int, payload.get("skipped", {}))


def site_specs(model) -> list[dict]:
    """Record the two paper-defined normalization sites in model order."""
    return [
        {"layer": layer, "kind": kind}
        for layer in range(1, len(decoder_layers(model)) + 1)
        for kind in ("pre_attention", "pre_mlp")
    ]


def final_token_activations(model, tok, prompt: str, completion: str, max_length: int):
    """Return ``[2L, H]`` normalized activations for the final completion token."""
    import torch

    prompt_ids = tok(wrap_prompt(tok, prompt), add_special_tokens=True).input_ids
    completion_ids = tok(completion, add_special_tokens=False).input_ids
    ids = (prompt_ids + completion_ids)[:max_length]
    if len(prompt_ids) >= len(ids):
        return None

    captured = []
    handles = []

    def capture(_module, _args, output):
        captured.append(output[0, -1].detach().to(torch.float32).cpu())

    try:
        for block in decoder_layers(model):
            handles.append(block.input_layernorm.register_forward_hook(capture))
            handles.append(block.post_attention_layernorm.register_forward_hook(capture))
        with torch.no_grad():
            model(
                input_ids=torch.tensor([ids], device=model.device),
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()
    expected = 2 * len(decoder_layers(model))
    if len(captured) != expected:
        raise RuntimeError(f"captured {len(captured)} norm sites, expected {expected}")
    return torch.stack(captured).double()


def _canonical_sign(vector):
    """Remove the arbitrary SVD sign so repeated fits serialize consistently."""
    index = int(vector.abs().argmax())
    return -vector if float(vector[index]) < 0 else vector


def build_plane(candidate_directions, omit_last: bool = True) -> dict:
    """Select the stable feature direction and PC0 steering-plane axis."""
    import torch

    candidates = torch.as_tensor(candidate_directions, dtype=torch.float32)
    if candidates.ndim != 2 or candidates.shape[0] < 3:
        raise ValueError("angular steering needs at least three candidate directions")
    usable = candidates[:-1] if omit_last else candidates
    norms = usable.norm(dim=-1, keepdim=True)
    if bool((norms <= 1e-8).any()):
        raise ValueError("a candidate feature direction is degenerate")
    unit = usable / norms
    mean_cosine = (unit @ unit.T).mean(dim=1)
    selected = int(mean_cosine.argmax())
    feature = unit[selected]

    centered = usable - usable.mean(dim=0, keepdim=True)
    _u, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    pc0 = _canonical_sign(vh[0])
    b1, b2 = normalized_basis(feature, pc0)
    explained = singular_values.square()
    ratio = explained / explained.sum().clamp_min(1e-12)
    return {
        "b1": b1,
        "b2": b2,
        "selected_candidate": selected,
        "mean_cosine": mean_cosine,
        "pc0_explained_variance_ratio": float(ratio[0]),
        "omitted_last_candidate": bool(omit_last),
    }


def finalise(state: State, sites: list[dict], args, provenance: dict) -> dict:
    import torch

    if not state.counts[SOURCE_PLATFORM] or not state.counts[TARGET_PLATFORM]:
        raise RuntimeError(f"both platform classes are required: {state.counts}")
    source_mean = state.sums[SOURCE_PLATFORM] / state.counts[SOURCE_PLATFORM]
    target_mean = state.sums[TARGET_PLATFORM] / state.counts[TARGET_PLATFORM]
    candidates = (source_mean - target_mean).float()
    plane = build_plane(candidates, omit_last=args.omit_final_site)
    selected_site = sites[plane["selected_candidate"]]
    return {
        "format": ARTIFACT_FORMAT,
        "method": "angular_steering",
        "paper": PAPER_URL,
        "base_model": args.model,
        "initial_adapter": args.initial_adapter or None,
        "variant": args.variant,
        "hidden_size": state.hidden_size,
        "source_platform": SOURCE_PLATFORM,
        "target_platform": TARGET_PLATFORM,
        "direction_orientation": "source minus target",
        "sites": sites,
        "basis": {"b1": plane["b1"], "b2": plane["b2"]},
        "candidate_directions": candidates,
        "selected_candidate": {
            "index": plane["selected_candidate"],
            **selected_site,
            "mean_cosine": float(plane["mean_cosine"][plane["selected_candidate"]]),
        },
        "counts": {
            **provenance,
            "n_read": state.index,
            "n_source_pooled": state.counts[SOURCE_PLATFORM],
            "n_target_pooled": state.counts[TARGET_PLATFORM],
            "skipped": dict(state.skipped),
        },
        "diagnostics": {
            "candidate_norms": candidates.norm(dim=-1).tolist(),
            "candidate_mean_cosine": plane["mean_cosine"].tolist(),
            "pc0_explained_variance_ratio": plane["pc0_explained_variance_ratio"],
        },
        "fit_config": {
            "model": args.model,
            "initial_adapter": args.initial_adapter or None,
            "variant": args.variant,
            "load_in_4bit": bool(args.load_in_4bit),
            "max_length": args.max_length,
            "pooling": "final completion token",
            "extraction": "after pre-Attention and pre-MLP normalization",
            "feature_direction": "maximum average cross-site cosine",
            "second_direction": "PC0 of candidate directions",
            "omit_final_site": bool(args.omit_final_site),
            "data_dir": str(args.data_dir),
            "torch_version": torch.__version__,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="target_lm", choices=VARIANTS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--initial-adapter", default="")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--load-in-4bit", dest="load_in_4bit", action="store_true", default=True)
    parser.add_argument("--bf16", dest="load_in_4bit", action="store_false")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ckpt-dir", default=os.environ.get("HARNESS_CKPT_DIR", ""))
    parser.add_argument(
        "--include-final-site",
        dest="omit_final_site",
        action="store_false",
        help="include the final pre-MLP candidate; the paper omits this late spike",
    )
    parser.set_defaults(omit_final_site=True)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    from checkpointing import resume_or_start, save_checkpoint

    examples, provenance = build_examples(args.data_dir, args.variant)
    if args.limit:
        half = max(1, args.limit // 2)
        examples = sorted(
            [e for e in examples if e["platform"] == SOURCE_PLATFORM][:half]
            + [e for e in examples if e["platform"] == TARGET_PLATFORM][:half],
            key=lambda e: e["post_id"],
        )
        provenance.update(
            {
                "limit": args.limit,
                "n_examples": len(examples),
                "n_source": sum(e["platform"] == SOURCE_PLATFORM for e in examples),
                "n_target": sum(e["platform"] == TARGET_PLATFORM for e in examples),
            }
        )

    root = Path(__file__).resolve().parents[4]
    tag = args.variant + ("" if args.load_in_4bit else ".bf16")
    out = args.out or root / "runs" / "angular_steering" / f"angular_steering.{tag}.pt"
    ckpt_dir = args.ckpt_dir or str(
        root / "runs" / "checkpoints" / f"angular_steering_{tag}"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    model, tok = load_model(args.model, args.load_in_4bit, args.initial_adapter or None)
    sites = site_specs(model)
    state = State(len(sites), model.config.hidden_size)

    def restore(checkpoint):
        state.restore(checkpoint.payload)

    start_step, _ = resume_or_start(ckpt_dir, restore=restore)
    state.index = start_step
    log.info("start_step=%d of %d posts", start_step, len(examples))
    started = time.time()
    for index in range(start_step, len(examples)):
        example = examples[index]
        try:
            activations = final_token_activations(
                model, tok, example["prompt"], example["completion"], args.max_length
            )
            reason = None if activations is not None else "no_completion_tokens"
        except Exception as exc:  # noqa: BLE001 - record and continue past one bad post
            log.warning("post %s failed: %s", example["post_id"], exc)
            activations, reason = None, "forward_error"
        if activations is None:
            state.skipped[reason] += 1
        else:
            state.add(example["platform"], activations)
        state.index = index + 1
        if state.index % args.save_every == 0 or state.index == len(examples):
            save_checkpoint(
                ckpt_dir,
                state.index,
                payload=state.payload(),
                meta={"counts": state.counts, "elapsed_s": round(time.time() - started, 1)},
                keep_last=2,
            )
            log.info("step %d/%d counts=%s", state.index, len(examples), state.counts)

    import torch

    artifact = finalise(state, sites, args, provenance)
    temporary = out.with_suffix(".pt.tmp")
    torch.save(artifact, temporary)
    os.replace(temporary, out)
    summary = {
        key: artifact[key]
        for key in (
            "format",
            "method",
            "paper",
            "base_model",
            "variant",
            "source_platform",
            "target_platform",
            "selected_candidate",
            "counts",
            "diagnostics",
            "fit_config",
        )
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
