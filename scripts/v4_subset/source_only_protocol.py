"""Source-only method-grid preparation, with complete 2048-token prompts."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from transfer_eval.data.build_training import TARGET_LM_PROMPT
from transfer_eval.data.v4 import BASE_MODEL, STYLES, VARIANTS
from transfer_eval.methods.lora.prompting import wrap_prompt

PROMPT_BUDGET = 2048
COMPLETION_BUDGET = 256
SEQUENCE_BUDGET = PROMPT_BUDGET + COMPLETION_BUDGET + 16
PAIR_SEED = 17


def training_manifest():
    """Shared prompt contract required by all adapter trainers."""
    return dict(
        prompt_template=TARGET_LM_PROMPT,
        selection=dict(source="val"),
        selection_note="Development from the four training subpopulations only",
        variants=list(VARIANTS),
        pairing="Uniform seeded random same-cell train source; shared across variants",
        prompt_budget=PROMPT_BUDGET,
        sequence_budget=SEQUENCE_BUDGET,
    )


def training_includes_source_text(variant, source_in_annotation_training=False):
    """Whether a variant's training prompt carries the paired source post's text.

    Paired always does. Aspect and Trait do only when requested, which matches the
    four-platform experiment. Inference prompts are unaffected either way.
    """
    if variant == "target_lm_paired":
        return True
    return source_in_annotation_training and variant in ("target_lm_aspect", "target_lm_trait")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose_source(target, pool):
    """Uniform seeded selection in the exact opposite-platform training cell."""
    candidates = sorted(
        [
            p
            for p in pool
            if p["cell_id"] == target["cell_id"]
            and p["platform"] != target["platform"]
            and p["selection_partition"] == "train"
        ],
        key=lambda p: p["post_id"],
    )
    if not candidates:
        raise ValueError(f"No train source for {target['post_id']}")
    seed = int.from_bytes(
        hashlib.blake2b(
            f"{PAIR_SEED}:random-pair:{target['post_id']}".encode(), digest_size=8
        ).digest(),
        "big",
    )
    return random.Random(seed).choice(candidates)


def fallback_profile(profile):
    """Keep every title/tag and the first two complete descriptions in source order."""
    return "\n\n".join(
        t["title"]
        + "\nKeywords: "
        + ", ".join(t["keywordTags"])
        + "\n"
        + "\n".join(t["descriptions"][:2])
        for t in profile["room_traits_json"]
    )


def render(tokenizer, source, target_platform, variant, include_text, profile):
    source_label = "LinkedIn" if source["platform"] == "linkedin" else "Reddit"
    target_label = "LinkedIn" if target_platform == "linkedin" else "Reddit"

    def prompt(profile_text=None):
        blocks = []
        if variant == "target_lm_aspect":
            # Preserve every annotation, including its original confidence.
            annotation = "\n".join(
                f"- {a['label']} ({a['confidence']})" for a in source["aspects"]
            )
            blocks.append("Source aspects:\n" + (annotation or "No annotated aspects.") + "\n")
        if variant == "target_lm_trait":
            blocks.append(f"{source_label} audience behavior profile:\n{profile_text}\n")
        if include_text:
            blocks.append(f"{source_label} source text:\n{source['text']}\n")
        return TARGET_LM_PROMPT.format(
            room=source["room_raw"],
            domain=source["domain"],
            topic=source["topic"],
            platform=target_label,
            content_block="\n".join(blocks),
        )

    def tokens(text):
        return len(
            tokenizer(wrap_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
        )

    mode = None
    if variant == "target_lm_trait":
        mode = "full"
        text = prompt(json.dumps(profile, ensure_ascii=False, separators=(",", ":")))
        if tokens(text) > PROMPT_BUDGET:
            mode = "titles_all_keywords_first_two_descriptions"
            text = prompt(fallback_profile(profile))
    else:
        text = prompt()
    n = tokens(text)
    if n > PROMPT_BUDGET:
        raise ValueError(
            f"Complete fallback/prompt too long: {source['post_id']}, {variant}, {n}"
        )
    return text, dict(
        prompt_tokens=n,
        profile_mode=mode,
        source_post_id=source["post_id"],
        source_platform=source["platform"],
        source_post_in_prompt=include_text,
        aspects_in_prompt=variant == "target_lm_aspect",
        traits_in_prompt=variant == "target_lm_trait",
        target_annotations_in_prompt=False,
        target_profile_in_prompt=False,
        n_source_aspects=len(source["aspects"]) if variant == "target_lm_aspect" else None,
    )


def prepare_source_only(original, run, source_in_annotation_training=False):
    from audit import audit
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    audit(original, tokenizer=tokenizer)
    posts = read(original / "selected_posts.jsonl")
    train = [p for p in posts if p["selection_partition"] == "train"]
    sources = {p["post_id"]: p for p in posts}
    profiles = {}
    hashes = {}
    for post in posts:
        key = (post["room"], post["platform"])
        if key in profiles:
            continue
        path = original.parent / "traits" / f"{key[0]}-{key[1]}.json"
        profiles[key] = json.loads(path.read_text())
        hashes[str(path)] = digest(path)
    prepared = run / "prepared"
    (prepared / "training").mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        (prepared / name).write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )

    prompt_audit = []
    pair_map = {
        p["post_id"]: choose_source(p, train)["post_id"]
        for p in posts
        if p["selection_partition"] in ("train", "dev")
    }
    for variant in VARIANTS:
        for partition, split in [("train", "train"), ("dev", "val")]:
            rows = []
            for target in posts:
                if target["platform"] != "reddit" or target["selection_partition"] != partition:
                    continue
                source = sources[pair_map[target["post_id"]]]
                text, meta = render(
                    tokenizer,
                    source,
                    "reddit",
                    variant,
                    training_includes_source_text(variant, source_in_annotation_training),
                    profiles[(source["room"], "linkedin")],
                )
                # Shared cell fields come from the completion, which is in the same cell.
                assert source["split"] == "train" and source["cell_id"] == target["cell_id"]
                n_completion = (
                    len(tokenizer(target["text"], add_special_tokens=False)["input_ids"]) + 1
                )
                assert n_completion <= COMPLETION_BUDGET
                assert meta["prompt_tokens"] + n_completion + 16 <= SEQUENCE_BUDGET
                rows.append(
                    dict(
                        post_id=target["post_id"],
                        cell_id=target["cell_id"],
                        room=target["room"],
                        domain=target["domain"],
                        topic=target["topic"],
                        platform="reddit",
                        split=split,
                        prompt=text,
                        completion=target["text"],
                        source_post_id=source["post_id"],
                        context_metadata=meta,
                    )
                )
                prompt_audit.append(
                    dict(stage=partition, variant=variant, target_id=target["post_id"], **meta)
                )
            write(
                f"training/{variant}.{'train' if partition == 'train' else 'dev'}.jsonl", rows
            )
        fit_rows = read(prepared / "training" / f"{variant}.train.jsonl")
        for target in train:
            if target["platform"] != "linkedin":
                continue
            source = sources[pair_map[target["post_id"]]]
            text, meta = render(
                tokenizer,
                source,
                "linkedin",
                variant,
                training_includes_source_text(variant, source_in_annotation_training),
                profiles[(source["room"], "reddit")],
            )
            fit_rows.append(
                dict(
                    post_id=target["post_id"],
                    cell_id=target["cell_id"],
                    platform="linkedin",
                    split="train",
                    prompt=text,
                    completion=target["text"],
                    context_metadata=meta,
                )
            )
        write(f"steering.{variant}.jsonl", fit_rows)
    manifest = training_manifest()
    (prepared / "training/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    inference = {}
    for task in read(original / "evaluation/tasks.test.jsonl"):
        source = sources[task["source_post_id"]]
        assert source["selection_partition"] == "test" and source["platform"] == "linkedin"
        for variant in VARIANTS:
            for style in STYLES:
                text, meta = render(
                    tokenizer,
                    source,
                    "reddit",
                    variant,
                    style == "with_source",
                    profiles[(source["room"], "linkedin")],
                )
                inference[f"{variant}:{style}:{task['task_id']}"] = dict(
                    prompt=text,
                    metadata=meta,
                    text_sha256=hashlib.sha256(task["source_text"].encode()).hexdigest(),
                )
                prompt_audit.append(
                    dict(stage="inference", variant=variant, style=style, **meta)
                )
    (prepared / "inference.json").write_text(
        json.dumps(inference, indent=2, sort_keys=True) + "\n"
    )
    write("prompt-audit.jsonl", prompt_audit)
    (prepared / "pair-map.json").write_text(
        json.dumps(pair_map, indent=2, sort_keys=True) + "\n"
    )
    # Exact completion inventories and ordering must match across all variants.
    for split in ["train", "dev"]:
        inventories = [
            [
                (r["post_id"], r["completion"])
                for r in read(prepared / "training" / f"{v}.{split}.jsonl")
            ]
            for v in VARIANTS
        ]
        assert all(x == inventories[0] for x in inventories)
    return dict(
        original_manifest_sha256=digest(original / "manifest.json"),
        profile_files=hashes,
        files={
            str(p.relative_to(prepared)): digest(p)
            for p in sorted(prepared.rglob("*"))
            if p.is_file()
        },
        max_prompt_tokens=max(r["prompt_tokens"] for r in prompt_audit),
        prompt_count=len(prompt_audit),
        source_only=True,
        source_text_in_training=[
            v for v in VARIANTS if training_includes_source_text(v, source_in_annotation_training)
        ],
        random_pair_seed=PAIR_SEED,
        fallback="All titles, all keywordTags, first two complete descriptions per title; no further truncation",
    )


class SourceOnlyConditioner:
    def __init__(self, run, variant, style):
        self.path = run / "prepared/inference.json"
        self.payload = json.loads(self.path.read_text())
        self.variant, self.style = variant, style

    def entry(self, task):
        entry = self.payload[f"{self.variant}:{self.style}:{task.task_id}"]
        if entry["text_sha256"] != hashlib.sha256(task.source_text.encode()).hexdigest():
            raise ValueError("Source input changed")
        return entry

    def render(self, task):
        return self.entry(task)["prompt"]

    def task_metadata(self, task):
        return dict(
            self.entry(task)["metadata"],
            training_variant=self.variant,
            inference_mode=self.style,
        )

    def describe(self):
        return dict(
            protocol="source-only-2048",
            variant=self.variant,
            style=self.style,
            frozen_prompts_sha256=digest(self.path),
            prompt_budget=PROMPT_BUDGET,
        )
