"""Shared conditional-LM prompt rendering used at training and inference."""

from __future__ import annotations

from pathlib import Path

from .schema import PostRecord

TARGET_LM_PROMPT = (
    "Audience: {room}\n"
    "Domain: {domain}\n"
    "Topic: {topic}\n"
    "Platform: {platform}\n"
    "{content_block}"
    "Write a {platform} post from this audience about this topic.\n"
)

CONTENT_BLOCK = (
    "--- content to carry across (from {source_platform}) ---\n"
    "{source_text}\n"
    "--- end content ---\n"
)

PLATFORM_LABELS = {"linkedin": "LinkedIn", "reddit": "Reddit"}

ASPECT_BLOCK = (
    "--- emphasise these aspects ---\n"
    "{aspect_lines}\n"
    "--- end aspects ---\n"
)

TRAIT_BLOCK = (
    "--- target audience behavioral profile ---\n"
    "{trait_lines}\n"
    "--- end behavioral profile ---\n"
)

SPLIT_TO_FILE = {"train": "train", "val": "dev", "test": "test"}

DEV_SELECTION_CAVEAT = (
    "Hyperparameters and the stopping epoch are selected on target_lm*.dev.jsonl. "
    "Its source split is recorded in data/training/manifest.json; heldout scoring "
    "is valid only when that dev file was carved deterministically from train."
)


def render_prompt(
    *,
    room: str,
    topic: str,
    domain: str,
    target_platform: str = "reddit",
    source_text: str | None = None,
    source_platform: str = "linkedin",
    aspects: list[dict] | None = None,
    traits: list[dict] | str | None = None,
    attribute_origin: str = "target",
) -> str:
    blocks = []
    if traits:
        if isinstance(traits, str):
            trait_text = traits
        else:
            trait_lines = []
            for trait in traits:
                trait_lines.append(f"{trait['title']}:")
                trait_lines.extend(f"- {keyword}" for keyword in trait["keywords"])
                for field in ("descriptions", "behavioralImplications", "decisionBiases"):
                    if trait.get(field):
                        trait_lines.append(f"{field}:")
                        trait_lines.extend(f"- {description}" for description in trait[field])
                for field in ("tensionAxis", "positionOnAxis", "internalVariability", "confidenceScore", "confidenceReasoning"):
                    if trait.get(field):
                        trait_lines.append(f"{field}: {trait[field]}")
            trait_text = "\n".join(trait_lines)
        template = TRAIT_BLOCK
        if attribute_origin == "source":
            template = template.replace("target audience", "source audience")
        blocks.append(template.format(trait_lines=trait_text))
    if aspects:
        aspect_lines = "\n".join(
            f"- {aspect['name']} ({float(aspect['score']):.1f})"
            for aspect in aspects
        )
        template = ASPECT_BLOCK
        if attribute_origin == "source":
            template = template.replace("emphasise these aspects", "source post aspects")
        blocks.append(template.format(aspect_lines=aspect_lines))
    if source_text is not None:
        blocks.append(
            CONTENT_BLOCK.format(
                source_platform=PLATFORM_LABELS.get(
                    source_platform, source_platform.replace("_", " ").title()
                ),
                source_text=source_text,
            )
        )
    return TARGET_LM_PROMPT.format(
        room=room.replace("_", " "),
        domain=domain,
        topic=topic.replace("_", " "),
        platform=PLATFORM_LABELS.get(
            target_platform, target_platform.replace("_", " ").title()
        ),
        content_block="".join(blocks),
    )


def chat_prompt_ids(tokenizer, prompt):
    """Normalize chat-template outputs across Transformers versions."""
    from collections.abc import Mapping
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )
    if isinstance(result, Mapping):
        result = result["input_ids"]
    if result and isinstance(result[0], (list, tuple)):
        if len(result) != 1:
            raise ValueError("Expected one chat prompt")
        result = result[0]
    return result


def _budget_source_prompt(tokenizer, prompt_budget, render, source_text):
    def tokens(prompt):
        return len(chat_prompt_ids(tokenizer, prompt))
    if source_text is None:
        prompt = render(None)
        if tokens(prompt) > prompt_budget:
            raise ValueError("Audience/topic/attribute context exceeds prompt budget")
        return prompt
    empty = render("")
    available = prompt_budget - tokens(empty) - 8
    if available < 1:
        raise ValueError("No source tokens fit after audience/topic/attributes")
    source_ids = tokenizer(source_text, add_special_tokens=False)["input_ids"]
    length = min(len(source_ids), available)
    while length >= 0:
        text = source_text if length == len(source_ids) else tokenizer.decode(source_ids[:length], skip_special_tokens=True)
        prompt = render(text)
        excess = tokens(prompt) - prompt_budget
        if excess <= 0:
            return prompt
        length -= max(1, excess)
    raise ValueError("Source prompt exceeds budget even without source tokens")


def render_budgeted_prompt(tokenizer, prompt_budget: int = 512, **kwargs) -> str:
    """Try the full trait profile; shorten descriptions only if it cannot fit."""
    traits = kwargs.get('traits')
    if isinstance(traits, list) and traits:
        # Test the profile without source text so source truncation cannot hide it.
        metadata = render_prompt(**{**kwargs, 'source_text': '' if kwargs.get('source_text') is not None else None})
        reserve = 9 if kwargs.get('source_text') is not None else 0
        if len(chat_prompt_ids(tokenizer, metadata)) + reserve > prompt_budget:
            kwargs = {**kwargs, 'traits': [dict(title=t['title'], keywords=t['keywords'],
                         descriptions=t.get('descriptions', [])[:2]) for t in traits]}
    return _budget_source_prompt(tokenizer, prompt_budget,
        lambda text: render_prompt(**{**kwargs, "source_text": text}), kwargs.get("source_text"))


def budget_recorded_prompt(tokenizer, prompt, prompt_budget=512):
    """Budget already-prepared prompts without changing pairing or attributes."""
    import re
    header = re.search(r"^--- content to carry across \(from [^\n]+\) ---\n", prompt, re.MULTILINE)
    if header is None:
        return _budget_source_prompt(tokenizer, prompt_budget, lambda _: prompt, None)
    before = prompt[:header.end()]
    source, separator, after = prompt[header.end():].rpartition("\n--- end content ---\n")
    if not separator:
        raise ValueError("Source prompt has no closing content delimiter")
    return _budget_source_prompt(tokenizer, prompt_budget,
        lambda text: before + text + separator + after, source)



def read_posts(
    data_dir: Path, splits: tuple[str, ...] = ("train", "val", "test")
) -> list[PostRecord]:
    records = []
    for split in splits:
        path = Path(data_dir) / f"posts.{split}.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                records.extend(
                    PostRecord.model_validate_json(line) for line in stream if line.strip()
                )
    return records


def build(*_args, **_kwargs):
    raise RuntimeError(
        "Dataset rebuilding is unavailable in this recovered checkout; use the "
        "already-versioned data/training files."
    )
