"""Build the train/val/test JSONL dataset from the raw CSV.

Pipeline
--------
1. Load + normalise the CSV, canonicalising audience-room names.
2. Group on (room, topic) and split by platform to reconstruct bilateral cells.
3. Keep cells with enough mass on both platforms; tier them dense vs sparse.
4. Reserve a fraction of cells as `heldout_cell` for zero-shot generalization.
5. Assign every post a split deterministically from hash(post_id, seed).
6. Emit posts.{split}.jsonl, cells.jsonl, tasks.{split}.jsonl, and a manifest.

Split design
------------
Splits are assigned at the *post* level, stratified within (cell, platform).
Cell-level splits were rejected: at the observed cell sizes (5-150 posts) a
cell-level split would leave single-digit cells per split, and every metric here
is a distribution comparison that needs a pool. Post-level splitting keeps every
cell represented in all three splits, and leakage is controlled instead by role:
a task's `exemplar_ids` are drawn only from train, while its
`target_reference_ids` come from the task's own split.

Orthogonally, `heldout_cell` cells are excluded from train/val entirely, giving
a genuine zero-shot generalization set for topics the transfer function has
never seen exemplars from.

Splits are a pure function of (post_id, seed): adding new scrapes never
reshuffles existing assignments, a necessary property given that the corpus
continues to grow.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ..config import LEGACY_LABEL_FIELDS, ROOM_CANONICAL_MAP, DatasetConfig
from .schema import CellRecord, LegacyLabels, PostRecord, TransferTask

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "post_id",
    "audience_room_name",
    "platform",
    "domain",
    "post_text",
    "post_type",
}
PLATFORMS = ("linkedin", "reddit")


def _slug(value: str) -> str:
    """Stable, filesystem- and id-safe form of a free-text label."""
    s = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower())
    return s.strip("_") or "unknown"


#: Entities that survive the scrape. `&amp;` dominates, `&gt;` is Reddit's
#: markdown quote marker, and `&lt;` appears in code snippets.
_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|apos|nbsp|#\d+|#x[0-9a-fA-F]+);")


def _unescape_entities(text: str) -> str:
    """Decode HTML entities left in the scraped text.

    This is not cosmetic. In the current corpus every post carrying an entity is
    a Reddit post, so `&amp;` is a token that appears on one platform and never
    on the other. The lexical platform classifier is free to key on it, and a
    transfer function would then be scored on whether it reproduces a scraping
    artefact rather than a property of how the audience writes. `&gt;` matters
    for a second reason: it is Reddit's markdown quote marker, so leaving it
    encoded destroys the quoting structure that the writing-habit features try
    to measure.

    Decoding is applied once. A double-encoded string (`&amp;gt;`) would need a
    second pass, and none are present, so a single pass is deliberate: repeating
    until stable would corrupt any post that legitimately discusses entities.
    """
    if "&" not in text:
        return text
    return _ENTITY.sub(lambda m: html.unescape(m.group(0)), text)


def _stable_unit(*parts: str, seed: int) -> float:
    """Deterministic float in [0, 1) from the given parts.

    Uses blake2b rather than Python's `hash()`, which is salted per-process and
    would make splits irreproducible across runs.
    """
    key = "|".join((*parts, str(seed))).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _assign_split(u: float, ratios: tuple[float, float, float]) -> str:
    train, val, _ = ratios
    if u < train:
        return "train"
    if u < train + val:
        return "val"
    return "test"


def load_frame(cfg: DatasetConfig) -> pd.DataFrame:
    """Load and normalise the raw CSV into the harness's internal frame.

    Note the entity unescaping applied to `post_text`; see `_unescape_entities`.
    """
    df = pd.read_csv(cfg.csv_path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{cfg.csv_path} is missing columns: {sorted(missing)}")

    n_raw = len(df)
    df["platform"] = df["platform"].str.strip().str.lower()
    df = df[df["platform"].isin(PLATFORMS)]

    df["post_text"] = df["post_text"].astype(str).map(_unescape_entities).str.strip()
    df["n_chars"] = df["post_text"].str.len()
    df = df[(df["n_chars"] >= cfg.min_chars) & (df["n_chars"] <= cfg.max_chars)]
    df = df.drop_duplicates(subset=["post_id"])
    # Identical text scraped under two ids is a duplicate for distributional
    # purposes even when post_id differs, and would inflate any pool overlap.
    df = df.drop_duplicates(subset=["post_text"])

    # A missing room is not an audience called "nan". Dataset v2 includes a
    # separate infusion whose LinkedIn rows carry job titles and whose Reddit
    # rows carry subreddits, but it does not provide a mapping between those
    # platform-specific labels. Slugging the missing value would pool all of
    # those unrelated populations into one apparently bilateral audience and
    # produce plausible-looking, invalid measurements.
    has_room = df["audience_room_name"].notna() & df["audience_room_name"].astype(str).str.strip().ne("")
    n_missing_room = int((~has_room).sum())
    if n_missing_room:
        log.warning(
            "Dropping %d rows without audience_room_name; subreddit/job_title "
            "cannot define a cross-platform room without an explicit mapping",
            n_missing_room,
        )
    df = df[has_room].copy()

    if cfg.room_mode == "canonical":
        df["room"] = df["audience_room_name"].map(ROOM_CANONICAL_MAP)
        unmapped = df["room"].isna()
        if unmapped.any():
            names = sorted(df.loc[unmapped, "audience_room_name"].unique())
            log.warning("Rooms absent from ROOM_CANONICAL_MAP, slugging: %s", names)
            df.loc[unmapped, "room"] = df.loc[unmapped, "audience_room_name"].map(_slug)
    elif cfg.room_mode == "strict":
        df["room"] = df["audience_room_name"].map(_slug)
    else:
        raise ValueError(f"Unknown room_mode {cfg.room_mode!r}; use strict|canonical")

    if cfg.topic_field not in df.columns:
        raise ValueError(f"topic_field {cfg.topic_field!r} is not a column")
    df["topic"] = df[cfg.topic_field].astype(str).str.strip()
    df = df[df["topic"].notna() & (df["topic"] != "") & (df["topic"] != "nan")]

    df["cell_id"] = df["room"] + "::" + df["topic"].map(_slug)

    log.info("Loaded %d rows, %d survived normalisation", n_raw, len(df))
    return df.reset_index(drop=True)


def select_cells(df: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    """Return the per-cell table, keeping only viable bilateral cells."""
    counts = (
        df.groupby(["cell_id", "platform"]).size().unstack(fill_value=0)
    )
    for p in PLATFORMS:
        if p not in counts.columns:
            counts[p] = 0

    viable = counts[
        (counts["linkedin"] >= cfg.min_posts_per_platform)
        & (counts["reddit"] >= cfg.min_posts_per_platform)
    ].copy()
    viable["tier"] = [
        "dense"
        if (li >= cfg.dense_min_posts_per_platform and rd >= cfg.dense_min_posts_per_platform)
        else "sparse"
        for li, rd in zip(viable["linkedin"], viable["reddit"], strict=True)
    ]

    # Hold out whole cells for zero-shot generalization. Sampling is
    # deterministic and restricted to sparse cells first, so the dense cells the
    # meeting flagged as the strongest modelling candidates stay in train.
    viable["_u"] = [
        _stable_unit(cid, "heldout", seed=cfg.seed) for cid in viable.index
    ]
    n_holdout = int(round(len(viable) * cfg.heldout_cell_frac))
    order = viable.sort_values(["tier", "_u"], ascending=[False, True])
    holdout_ids = set(order.index[:n_holdout])
    viable["heldout_cell"] = [cid in holdout_ids for cid in viable.index]

    log.info(
        "Cells: %d viable (%d dense, %d sparse), %d held out for zero-shot",
        len(viable),
        (viable["tier"] == "dense").sum(),
        (viable["tier"] == "sparse").sum(),
        len(holdout_ids),
    )
    return viable.drop(columns=["_u"])


def assign_splits(df: pd.DataFrame, cells: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    """Attach a `split` column to every post in a viable cell."""
    df = df[df["cell_id"].isin(cells.index)].copy()

    heldout = set(cells.index[cells["heldout_cell"]])
    splits = []
    for post_id, cell_id in zip(df["post_id"], df["cell_id"], strict=True):
        if cell_id in heldout:
            # Held-out cells contribute to test only; that is the whole point.
            splits.append("test")
        else:
            u = _stable_unit(str(post_id), "split", seed=cfg.seed)
            splits.append(_assign_split(u, cfg.split_ratios))
    df["split"] = splits
    return df


def _post_records(df: pd.DataFrame) -> list[PostRecord]:
    records = []
    for row in df.itertuples(index=False):
        legacy = LegacyLabels(
            **{
                f: (getattr(row, f, None) if pd.notna(getattr(row, f, None)) else None)
                for f in LEGACY_LABEL_FIELDS
            }
        )
        records.append(
            PostRecord(
                post_id=str(row.post_id),
                cell_id=row.cell_id,
                room=row.room,
                room_raw=row.audience_room_name,
                topic=row.topic,
                platform=row.platform,
                domain=str(row.domain),
                text=row.post_text,
                post_type=str(row.post_type),
                post_date=str(row.post_date) if pd.notna(getattr(row, "post_date", None)) else None,
                url=str(row.post_url) if pd.notna(getattr(row, "post_url", None)) else None,
                source=str(row.source) if pd.notna(getattr(row, "source", None)) else None,
                subreddit=(
                    str(row.subreddit).strip()
                    if pd.notna(getattr(row, "subreddit", None))
                    and str(row.subreddit).strip()
                    else None
                ),
                job_title=(
                    str(row.job_title).strip()
                    if pd.notna(getattr(row, "job_title", None))
                    and str(row.job_title).strip()
                    else None
                ),
                n_chars=int(row.n_chars),
                split=row.split,
                legacy_labels=legacy,
            )
        )
    return records


def _cell_records(df: pd.DataFrame, cells: pd.DataFrame) -> list[CellRecord]:
    index: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(
        lambda: {p: {"train": [], "val": [], "test": []} for p in PLATFORMS}
    )
    domains: dict[str, set[str]] = defaultdict(set)
    for row in df.itertuples(index=False):
        index[row.cell_id][row.platform][row.split].append(str(row.post_id))
        domains[row.cell_id].add(str(row.domain))

    out = []
    for cell_id, meta in cells.iterrows():
        room, _, _ = cell_id.partition("::")
        topic = df.loc[df["cell_id"] == cell_id, "topic"].iloc[0]
        out.append(
            CellRecord(
                cell_id=cell_id,
                room=room,
                topic=topic,
                tier=meta["tier"],
                heldout_cell=bool(meta["heldout_cell"]),
                n_linkedin=int(meta["linkedin"]),
                n_reddit=int(meta["reddit"]),
                post_ids=index[cell_id],
                domains=sorted(domains[cell_id]),
            )
        )
    return out


def _task_records(
    df: pd.DataFrame,
    cell_records: list[CellRecord],
    source_platform: str,
    target_platform: str,
) -> list[TransferTask]:
    """Build one transfer task per source post.

    Reference and exemplar pools are wired here so that a transfer function
    never has to reason about leakage: `exemplar_ids` is always train-split
    target text, `target_reference_ids` is always same-split target text.
    """
    by_cell = {c.cell_id: c for c in cell_records}
    text_by_id = dict(zip(df["post_id"].astype(str), df["post_text"], strict=True))
    domain_by_cell = {c.cell_id: (c.domains[0] if c.domains else "unknown") for c in cell_records}

    tasks = []
    src = df[df["platform"] == source_platform]
    for row in src.itertuples(index=False):
        cell = by_cell.get(row.cell_id)
        if cell is None:
            continue
        refs = cell.post_ids[target_platform][row.split]
        if not refs:
            # No held-out target mass in this split for this cell: the task
            # would be unscoreable, so it is dropped rather than emitted.
            continue
        exemplars = [] if cell.heldout_cell else cell.post_ids[target_platform]["train"]
        tasks.append(
            TransferTask(
                task_id=f"{row.cell_id}::{row.post_id}",
                cell_id=row.cell_id,
                room=row.room,
                topic=row.topic,
                domain=domain_by_cell[row.cell_id],
                split=row.split,
                source_platform=source_platform,
                target_platform=target_platform,
                source_post_id=str(row.post_id),
                source_text=text_by_id[str(row.post_id)],
                target_reference_ids=refs,
                exemplar_ids=exemplars,
                heldout_cell=cell.heldout_cell,
            )
        )
    return tasks


def _rebuild_tasks_for_heldout(
    tasks: list[TransferTask], cell_records: list[CellRecord]
) -> list[TransferTask]:
    """Re-point val and test tasks at the union of both reference pools.

    Exemplars are unchanged, because they are drawn from train in every case.
    Only the scoring references widen.
    """
    by_cell = {c.cell_id: c for c in cell_records}
    out = []
    for task in tasks:
        if task.split not in ("val", "test"):
            continue
        cell = by_cell.get(task.cell_id)
        if cell is None:
            continue
        refs = (
            cell.post_ids[task.target_platform]["val"]
            + cell.post_ids[task.target_platform]["test"]
        )
        if not refs:
            continue
        out.append(task.model_copy(update={"split": "heldout", "target_reference_ids": refs}))
    return out


def _write_jsonl(path: Path, records: Iterable[BaseModelLike]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
            n += 1
    return n


# Structural type alias for readability in the signature above.
BaseModelLike = object


def build(
    cfg: DatasetConfig,
    source_platform: str = "linkedin",
    target_platform: str = "reddit",
) -> dict:
    """Run the full build and write all artifacts. Returns the manifest."""
    df = load_frame(cfg)
    cells = select_cells(df, cfg)
    if cells.empty:
        raise RuntimeError(
            "No bilateral cells met the thresholds. Lower "
            "min_posts_per_platform or switch room_mode to 'canonical'."
        )
    df = assign_splits(df, cells, cfg)

    out = cfg.out_dir
    posts = _post_records(df)
    cell_records = _cell_records(df, cells)
    tasks = _task_records(df, cell_records, source_platform, target_platform)

    counts: dict[str, dict[str, int]] = {"posts": {}, "tasks": {}}
    for split in ("train", "val", "test"):
        counts["posts"][split] = _write_jsonl(
            out / f"posts.{split}.jsonl", [p for p in posts if p.split == split]
        )
        counts["tasks"][split] = _write_jsonl(
            out / f"tasks.{split}.jsonl", [t for t in tasks if t.split == split]
        )

    # A merged evaluation split combining val and test. Both are held out from
    # every transfer function's exemplar pool, so merging them is leakage-free
    # and roughly doubles the reference mass available per cell. That matters
    # because the distribution-aware metrics require a minimum number of
    # references per cell and are otherwise limited by split fragmentation
    # rather than by corpus size.
    heldout_posts = [p for p in posts if p.split in ("val", "test")]
    heldout_tasks = _rebuild_tasks_for_heldout(tasks, cell_records)
    counts["posts"]["heldout"] = _write_jsonl(out / "posts.heldout.jsonl", heldout_posts)
    counts["tasks"]["heldout"] = _write_jsonl(out / "tasks.heldout.jsonl", heldout_tasks)

    _write_jsonl(out / "cells.jsonl", cell_records)

    manifest = {
        "config": cfg.to_dict(),
        "direction": {"source": source_platform, "target": target_platform},
        "n_cells": len(cell_records),
        "n_dense_cells": sum(1 for c in cell_records if c.tier == "dense"),
        "n_heldout_cells": sum(1 for c in cell_records if c.heldout_cell),
        "n_posts": len(posts),
        "n_tasks": len(tasks),
        "counts": counts,
        "platform_totals": df["platform"].value_counts().to_dict(),
        "cells": [
            {
                "cell_id": c.cell_id,
                "room": c.room,
                "topic": c.topic,
                "tier": c.tier,
                "heldout_cell": c.heldout_cell,
                "n_linkedin": c.n_linkedin,
                "n_reddit": c.n_reddit,
            }
            for c in sorted(cell_records, key=lambda c: -(c.n_linkedin + c.n_reddit))
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Wrote dataset to %s", out)
    return manifest
