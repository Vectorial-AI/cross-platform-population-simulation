"""Prompt and deterministic split rules for the four-platform V4 study."""

from __future__ import annotations

import hashlib

from .build_training import TARGET_LM_PROMPT

PLATFORMS = ("linkedin", "reddit", "quora", "twitter")
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_aspect", "target_lm_trait")
STYLES = ("with_source", "without_source")
SEED = 20261005


def digest(namespace: str, value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(f"{SEED}:{namespace}:{value}".encode(), digest_size=8).digest(),
        "big",
    )


def development_post(post_id: str) -> bool:
    return digest("development", post_id) / 2**64 < 0.15


def render_prompt(
    *,
    audience: str,
    domain: str,
    topic: str,
    source_platform: str,
    target_platform: str,
    variant: str,
    source_text: str | None,
    source_aspects: list[dict] | None = None,
    source_profile: str | None = None,
) -> str:
    """Order is shared by training and inference: context, then source post."""
    if variant not in VARIANTS or source_platform not in PLATFORMS or target_platform not in PLATFORMS:
        raise ValueError("Invalid V4 full-data condition")
    if source_platform == target_platform:
        raise ValueError("Source and target platforms must differ")
    blocks = []
    if variant == "target_lm_aspect":
        if source_aspects is None:
            lines = "Annotation unavailable."
        else:
            lines = "\n".join(
                f"- {aspect['label']} ({float(aspect['confidence']):.1f})"
                for aspect in source_aspects
            ) or "No annotated aspects."
        blocks.append(f"{source_platform.title()} source aspects:\n{lines}\n")
    elif variant == "target_lm_trait":
        if not source_profile:
            raise ValueError("Source-platform audience profile is required")
        blocks.append(f"{source_platform.title()} audience behavior profile:\n{source_profile}\n")
    if source_text is not None:
        blocks.append(f"{source_platform.title()} source text:\n{source_text}\n")
    return TARGET_LM_PROMPT.format(
        room=audience,
        domain=domain,
        topic=topic,
        platform=target_platform.title(),
        content_block="\n".join(blocks),
    )
