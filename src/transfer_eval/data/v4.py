"""Shared, strict prompt and selection rules for the V4 audience holdout study."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from .build_training import TARGET_LM_PROMPT

BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 20261002
TRAIN_AUDIENCES = (
    "E Commerce Merchant",
    "Instructional Designer",
    "Restaurant Owner",
    "Startup Founder",
)
TEST_AUDIENCES = ("K 12 Teacher", "Venture Capitalist")
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_aspect", "target_lm_trait")
STYLES = ("with_source", "without_source")


def digest(namespace, value):
    return int.from_bytes(
        hashlib.blake2b(f"{SEED}:{namespace}:{value}".encode(), digest_size=8).digest(), "big"
    )


def partition(audience, post_id):
    if audience in TEST_AUDIENCES:
        return "test"
    if audience not in TRAIN_AUDIENCES:
        raise ValueError(f"Unselected audience: {audience}")
    return "dev" if digest("train-dev", post_id) / 2**64 < 0.15 else "train"


def token_ids(result):
    """Tokenizers may return IDs or a BatchEncoding, never count its fields."""
    ids = result["input_ids"] if isinstance(result, Mapping) else result
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("Expected one tokenized input")
        ids = ids[0]
    return ids


def count_text(tokenizer, text):
    return len(token_ids(tokenizer(text, add_special_tokens=False)))


def check_budget(tokenizer, prompt, completion=None):
    wrapped = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    n_prompt = count_text(tokenizer, wrapped)
    n_completion = count_text(tokenizer, completion) + 1 if completion is not None else 0
    if n_prompt > 512 or n_completion > 256 or n_prompt + n_completion > 768:
        raise ValueError(
            f"V4 token budget exceeded: prompt={n_prompt}, completion={n_completion}"
        )
    return {"prompt": n_prompt, "completion": n_completion}


def select_profile(profile, tokenizer, budget=160):
    traits = profile["room_traits_json"]
    selected = []
    text = ""
    for di in range(max((len(t["descriptions"]) for t in traits), default=0)):
        for ti, trait in enumerate(traits):
            if di >= len(trait["descriptions"]):
                continue
            description = trait["descriptions"][di]
            block = f"{trait['title']}:\n{description}"
            proposed = "\n\n".join(filter(None, (text, block)))
            if count_text(tokenizer, proposed) <= budget:
                text = proposed
                selected.append(
                    dict(
                        trait_index=ti,
                        description_index=di,
                        title=trait["title"],
                        text=description,
                        description_tokens=count_text(tokenizer, description),
                        block_tokens=count_text(tokenizer, block),
                    )
                )
    if not selected:
        raise ValueError("No complete trait description fits the profile budget")
    return dict(
        text=text, tokens=count_text(tokenizer, text), budget=budget, selections=selected
    )


def render_v4(
    *,
    audience,
    domain,
    topic,
    variant,
    source_text=None,
    source_aspects=None,
    target_aspects=None,
    source_profile=None,
    target_profile=None,
):
    if variant not in VARIANTS:
        raise ValueError(variant)
    blocks = []
    if variant == "target_lm_aspect":
        if source_aspects is None:
            raise ValueError("Exact source-post annotation record is required")
        for label, aspects in (
            ("Source aspects", source_aspects),
            ("Target aspects", target_aspects),
        ):
            if aspects is not None:
                lines = "\n".join(
                    f"- {a['label']} ({float(a['confidence']):.1f})" for a in aspects
                )
                blocks.append(f"{label}:\n{lines or 'No annotated aspects.'}\n")
    if variant == "target_lm_trait":
        if not source_profile:
            raise ValueError("LinkedIn audience profile is required")
        blocks.append(f"LinkedIn audience behavior profile:\n{source_profile}\n")
        if target_profile is not None:
            blocks.append(f"Reddit audience behavior profile:\n{target_profile}\n")
    if source_text is not None:
        blocks.append(f"LinkedIn source text:\n{source_text}\n")
    return TARGET_LM_PROMPT.format(
        room=audience,
        domain=domain,
        topic=topic,
        platform="Reddit",
        content_block="\n".join(blocks),
    )
