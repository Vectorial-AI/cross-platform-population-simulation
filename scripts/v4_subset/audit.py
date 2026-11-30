"""Independent frozen-input integrity and leakage audit; no model execution."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from build import DEFAULT_OUT, retrieve, sha
from transformers import AutoTokenizer

from transfer_eval.data.schema import CellRecord, PostRecord, TransferTask
from transfer_eval.data.v4 import (
    BASE_MODEL,
    STYLES,
    TEST_AUDIENCES,
    TRAIN_AUDIENCES,
    VARIANTS,
    check_budget,
    partition,
    render_v4,
)
from transfer_eval.transfer.v4_conditioning import V4Conditioner


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(data, tokenizer=None):
    manifest = json.loads((data / "manifest.json").read_text())
    for filename, expected in manifest["files"].items():
        require(sha(data / filename) == expected, f"Frozen input changed: {filename}")
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    posts = read(data / "selected_posts.jsonl")
    by_id = {p["post_id"]: p for p in posts}
    require(len(posts) == len(by_id) == 960, "Expected 960 distinct posts")
    require(
        len({" ".join(p["text"].split()) for p in posts}) == 960, "Duplicate normalized text"
    )
    excluded = set(json.loads((data / "excluded_annotation_ids.json").read_text()))
    require(not excluded & by_id.keys(), "Conflicting annotations selected")
    require(
        Counter(p["selection_partition"] for p in posts)
        == {"train": 672, "dev": 96, "test": 192},
        "Wrong partition sizes",
    )
    for p in posts:
        PostRecord(**p)
        require(
            partition(p["room_raw"], p["post_id"]) == p["selection_partition"],
            "Partition drift",
        )
        require(
            p["room_raw"] in (TEST_AUDIENCES if p["split"] == "test" else TRAIN_AUDIENCES),
            "Audience leakage",
        )
        require(p["platform"] != "reddit" or p["aspects"], "Empty Reddit annotations")
    for split in ("train", "val", "test"):
        require(
            read(data / "evaluation" / f"posts.{split}.jsonl")
            == [p for p in posts if p["split"] == split],
            "Evaluation corpus differs",
        )
    cells = read(data / "evaluation/cells.jsonl")
    require(len(cells) == 12, "Expected twelve audience/topic cells")
    for cell in cells:
        CellRecord(**cell)
        pool = [p for p in posts if p["cell_id"] == cell["cell_id"]]
        for platform in ("linkedin", "reddit"):
            for split in ("train", "val", "test"):
                require(
                    cell["post_ids"][platform][split]
                    == [
                        p["post_id"]
                        for p in pool
                        if p["platform"] == platform and p["split"] == split
                    ],
                    "Cell membership mismatch",
                )
        counts = Counter((p["platform"], p["selection_partition"]) for p in pool)
        expected = {"test": 24} if cell["heldout_cell"] else {"train": 42, "dev": 6}
        require(
            counts
            == {
                (platform, part): n
                for platform in ("linkedin", "reddit")
                for part, n in expected.items()
            },
            "Cell quota mismatch",
        )
    profiles = json.loads((data / "profile_selection.json").read_text())
    for part, n in (("train", 336), ("dev", 48)):
        reference = {
            p["post_id"]
            for p in posts
            if p["platform"] == "reddit" and p["selection_partition"] == part
        }
        retrieved = {}
        for variant in VARIANTS:
            rows = read(data / "training" / f"{variant}.{part}.jsonl")
            require(
                len(rows) == n and {r["post_id"] for r in rows} == reference,
                "Completion sets differ",
            )
            for row in rows:
                target = by_id[row["post_id"]]
                require(row["completion"] == target["text"], "Completion is not authentic")
                source = None
                if variant in ("target_lm_paired", "target_lm_aspect"):
                    source = by_id[row["source_post_id"]]
                    require(
                        source["platform"] == "linkedin"
                        and source["selection_partition"] == "train"
                        and source["cell_id"] == target["cell_id"],
                        "Retrieval leakage",
                    )
                    if variant == "target_lm_paired":
                        pool = [
                            p
                            for p in posts
                            if p["cell_id"] == target["cell_id"]
                            and p["platform"] == "linkedin"
                            and p["selection_partition"] == "train"
                        ]
                        best, _ = retrieve(target, pool)
                        require(
                            best["post_id"] == source["post_id"],
                            "Retrieval is not TF-IDF argmax",
                        )
                        retrieved[row["post_id"]] = source["post_id"]
                    else:
                        require(
                            retrieved[row["post_id"]] == source["post_id"],
                            "Paired and aspect sources differ",
                        )
                expected_prompt = render_v4(
                    audience=target["room_raw"],
                    domain=target["domain"],
                    topic=target["topic"],
                    variant=variant,
                    source_text=source["text"] if variant == "target_lm_paired" else None,
                    source_aspects=source["aspects"] if variant == "target_lm_aspect" else None,
                    target_aspects=target["aspects"] if variant == "target_lm_aspect" else None,
                    source_profile=profiles[f"{target['room']}::linkedin"]["text"]
                    if variant == "target_lm_trait"
                    else None,
                    target_profile=profiles[f"{target['room']}::reddit"]["text"]
                    if variant == "target_lm_trait"
                    else None,
                )
                require(row["prompt"] == expected_prompt, "Training conditioning mismatch")
                check_budget(tokenizer, row["prompt"], row["completion"])
    tasks = [TransferTask(**r) for r in read(data / "evaluation/tasks.test.jsonl")]
    require(
        len(tasks) == len({t.source_post_id for t in tasks}) == 96,
        "Expected 96 distinct test inputs",
    )
    for task in tasks:
        source = by_id[task.source_post_id]
        require(
            source["split"] == "test"
            and source["platform"] == "linkedin"
            and task.source_text == source["text"],
            "Wrong test source",
        )
        require(
            not task.exemplar_ids and task.heldout_cell and task.split == "test",
            "Held-out audience has exemplars",
        )
        expected = {
            p["post_id"]
            for p in posts
            if p["cell_id"] == task.cell_id
            and p["platform"] == "reddit"
            and p["split"] == "test"
        }
        require(
            len(expected) == len(task.target_reference_ids) == 24
            and set(task.target_reference_ids) == expected,
            "Test reference mismatch",
        )
    frozen_prompts = {
        (r["task_id"], r["variant"], r["style"]): r["prompt"]
        for r in read(data / "inference_prompts.jsonl")
    }
    require(len(frozen_prompts) == 768, "Expected all eight inference conditions")
    for variant in VARIANTS:
        for style in STYLES:
            conditioner = V4Conditioner(data / "source_context.json", variant, style)
            for task in tasks:
                prompt = conditioner.render(task)
                require(
                    prompt == frozen_prompts[task.task_id, variant, style],
                    "Inference renderer drift",
                )
                check_budget(tokenizer, prompt)
    for task in tasks:
        require(
            frozen_prompts[task.task_id, "target_lm", "without_source"]
            == frozen_prompts[task.task_id, "target_lm_paired", "without_source"],
            "Base/paired source-free mismatch",
        )
    return dict(
        status="passed",
        posts=len(posts),
        test_inputs=len(tasks),
        inference_prompts=len(frozen_prompts),
        training_variants=len(VARIANTS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps(audit(args.data_dir), indent=2))
