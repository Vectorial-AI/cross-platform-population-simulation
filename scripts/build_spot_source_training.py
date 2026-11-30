#!/usr/bin/env python
"""Build the train-only LinkedIn source task used for SPoT prompt transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from transfer_eval.data.build_training import TARGET_LM_PROMPT, render_prompt

SEED = 20260722
DEV_FRACTION = 0.15


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def is_dev(post_id: str, seed: int = SEED, fraction: float = DEV_FRACTION) -> bool:
    """Make an append-safe source-task dev selection from original train posts."""
    digest = hashlib.blake2b(
        f"spot-source-selection:{seed}:{post_id}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") / 2**64 < fraction


def build_records(posts: list[dict], heldout_by_cell: dict[str, bool]) -> tuple[list[dict], dict]:
    seen: set[str] = set()
    eligible: list[dict] = []
    dropped = Counter()
    for post in posts:
        if post["split"] != "train":
            raise ValueError(f"{post['post_id']} is not from the train split")
        if post["platform"] != "linkedin":
            dropped["platform"] += 1
            continue
        text = post["text"].strip()
        if len(text) < 30:
            dropped["min_chars"] += 1
            continue
        if len(text) > 8000:
            dropped["max_chars"] += 1
            continue
        if text in seen:
            dropped["duplicate_text"] += 1
            continue
        seen.add(text)
        eligible.append(
            {
                "post_id": post["post_id"],
                "cell_id": post["cell_id"],
                "room": post["room"],
                "topic": post["topic"],
                "domain": post["domain"],
                "platform": "linkedin",
                # This remains train: "dev" below is a model-selection carveout,
                # not the corpus split, and no val/test post may enter SPoT.
                "split": "train",
                "heldout_cell": heldout_by_cell.get(post["cell_id"], False),
                "prompt": render_prompt(
                    room=post["room"],
                    topic=post["topic"],
                    domain=post["domain"],
                    target_platform="linkedin",
                ),
                "completion": text,
                "n_chars": len(text),
            }
        )

    train = [record for record in eligible if not is_dev(record["post_id"])]
    dev = [record for record in eligible if is_dev(record["post_id"])]
    if not train or not dev:
        raise ValueError("deterministic SPoT split produced an empty train or dev set")
    return train, {"dev": dev, "dropped": dict(dropped), "n_eligible": len(eligible)}


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/study3")
    parser.add_argument("--out-dir", default="data/study3/training_spot_source")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    posts = _read_jsonl(data_dir / "posts.train.jsonl")
    cells = _read_jsonl(data_dir / "cells.jsonl")
    heldout_by_cell = {cell["cell_id"]: cell["heldout_cell"] for cell in cells}
    train, details = build_records(posts, heldout_by_cell)
    dev = details.pop("dev")
    train.sort(key=lambda record: record["post_id"])
    dev.sort(key=lambda record: record["post_id"])

    _write_jsonl(out_dir / "target_lm.train.jsonl", train)
    _write_jsonl(out_dir / "target_lm.dev.jsonl", dev)
    manifest = {
        "method": "SPoT (soft prompt transfer)",
        "source_task": "conditional language modelling of authentic LinkedIn posts",
        "source_corpus": str(data_dir / "posts.train.jsonl"),
        "target_platform": "linkedin",
        "seed": SEED,
        "selection": {
            "source_split": "train",
            "dev_fraction": DEV_FRACTION,
            "rule": "blake2b(spot-source-selection, seed, post_id)",
        },
        "filters": {
            "platform": "linkedin",
            "min_chars": 30,
            "max_chars": 8000,
            "dedupe": "exact completion text",
        },
        "counts": {
            "train": len(train),
            "dev": len(dev),
            "eligible": details["n_eligible"],
            "train_cells": len({record["cell_id"] for record in train}),
            "dev_cells": len({record["cell_id"] for record in dev}),
        },
        "dropped": details["dropped"],
        "prompt_template": TARGET_LM_PROMPT,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
