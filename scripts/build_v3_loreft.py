#!/usr/bin/env python
"""Build the approved post-level V3 LinkedIn-to-Reddit LoReFT dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data_v3"
OUT = V3 / "harness"
TRAINING = V3 / "training"
SEED = 20260722
MIN_POSTS = 5

sys.path.insert(0, str(ROOT / "src"))
from transfer_eval.data.build_training import render_prompt  # noqa: E402


def unit(namespace: str, *parts: str) -> float:
    payload = "|".join((namespace, str(SEED), *map(str, parts))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") / 2**64


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def dump(stream, record: dict) -> None:
    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def traits() -> tuple[set[str], dict[str, list[dict]]]:
    audiences, profiles = set(), {}
    for path in sorted((V3 / "index/subpopulation_index").glob("*.json")):
        if path.name.startswith("_"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        available = set(data.get("platforms_available", []))
        by_platform = data.get("traits", {}).get("by_platform", {})
        if {"linkedin", "reddit"} <= available and "reddit" in by_platform:
            audiences.add(data["audience_type"])
            profiles[slug(data["audience_type"])] = [
                {
                    "title": item["title"],
                    "keywords": item.get("keywordTags", item.get("keywords", []))[:2],
                }
                for item in by_platform["reddit"].get("traits", [])
            ]
    return audiences, profiles


def populate(db: sqlite3.Connection, audiences: set[str]) -> Counter:
    db.executescript("""
      CREATE TABLE posts(pid TEXT PRIMARY KEY, audience TEXT, room TEXT, topic TEXT,
        domain TEXT, platform TEXT, profile TEXT, text TEXT, post_type TEXT,
        post_date TEXT, url TEXT, n_chars INTEGER, cell TEXT, split TEXT,
        heldout INTEGER DEFAULT 0);
      CREATE UNIQUE INDEX unique_text ON posts(text);
    """)
    counts = Counter()
    csv.field_size_limit(sys.maxsize)
    with (V3 / "final_dataset_v3.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            platform = row["platform"].strip().lower()
            audience = row["audience_type"].strip()
            topic, text = row["canonical_topic"].strip(), row["post_text"].strip()
            if platform not in {"linkedin", "reddit"} or audience not in audiences:
                continue
            if (
                not row["audience_room_name"].strip()
                or not topic
                or not 30 <= len(text) <= 8000
            ):
                counts["filtered"] += 1
                continue
            room = slug(audience)
            cell = f"{room}::{slug(topic)}"
            values = (
                row["post_id"].strip(),
                audience,
                room,
                topic,
                row["domain"].strip(),
                platform,
                row["profile_id"].strip() or row["post_id"].strip(),
                text,
                row["post_type"].strip() or None,
                row["post_date"].strip() or None,
                row["post_url"].strip() or None,
                len(text),
                cell,
            )
            try:
                db.execute(
                    "INSERT INTO posts(pid,audience,room,topic,domain,platform,profile,text,post_type,post_date,url,n_chars,cell) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    values,
                )
            except sqlite3.IntegrityError:
                counts["duplicate"] += 1
    db.commit()
    db.execute("CREATE INDEX by_cell_platform ON posts(cell,platform)")
    viable = []
    query = "SELECT cell,audience,SUM(platform='linkedin'),SUM(platform='reddit') FROM posts GROUP BY cell"
    for cell, audience, n_li, n_rd in db.execute(query):
        if n_li >= MIN_POSTS and n_rd >= MIN_POSTS:
            viable.append((cell, audience, n_li, n_rd))
    db.execute(
        "CREATE TABLE viable(cell TEXT PRIMARY KEY,audience TEXT,n_li INTEGER,n_rd INTEGER,heldout INTEGER)"
    )
    for cell, audience, n_li, n_rd in viable:
        heldout = int(
            unit(
                "v3-heldout-cell",
                audience,
                next(db.execute("SELECT topic FROM posts WHERE cell=? LIMIT 1", (cell,)))[0],
            )
            < 0.15
        )
        db.execute(
            "INSERT INTO viable VALUES(?,?,?,?,?)", (cell, audience, n_li, n_rd, heldout)
        )
        db.execute("UPDATE posts SET heldout=? WHERE cell=?", (heldout, cell))
    for pid, platform, _cell, heldout in db.execute(
        "SELECT p.pid,p.platform,p.cell,v.heldout FROM posts p JOIN viable v USING(cell)"
    ):
        if heldout:
            split = "test"
        else:
            value = unit("v3-corpus-split", platform, pid)
            split = "train" if value < 0.70 else ("val" if value < 0.85 else "test")
        db.execute("UPDATE posts SET split=? WHERE pid=?", (split, pid))
    db.commit()
    return counts


def write_harness(db: sqlite3.Connection) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    post_streams = {
        s: (OUT / f"posts.{s}.jsonl").open("w", encoding="utf-8")
        for s in ("train", "val", "test")
    }
    post_ids = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts = Counter()
    query = "SELECT pid,cell,room,audience,topic,platform,domain,text,post_type,post_date,url,n_chars,split FROM posts WHERE split IS NOT NULL ORDER BY pid"
    for (
        pid,
        cell,
        room,
        audience,
        topic,
        platform,
        domain,
        text,
        post_type,
        post_date,
        url,
        n_chars,
        split,
    ) in db.execute(query):
        dump(
            post_streams[split],
            {
                "post_id": pid,
                "cell_id": cell,
                "room": room,
                "room_raw": audience,
                "topic": topic,
                "platform": platform,
                "domain": domain,
                "text": text,
                "post_type": post_type,
                "post_date": post_date,
                "url": url,
                "n_chars": n_chars,
                "split": split,
            },
        )
        post_ids[cell][platform][split].append(pid)
        counts[f"posts_{split}"] += 1
    for stream in post_streams.values():
        stream.close()
    with (OUT / "cells.jsonl").open("w", encoding="utf-8") as stream:
        for cell, _audience, n_li, n_rd, heldout in db.execute(
            "SELECT cell,audience,n_li,n_rd,heldout FROM viable ORDER BY cell"
        ):
            room, topic, domain = next(
                db.execute("SELECT room,topic,domain FROM posts WHERE cell=? LIMIT 1", (cell,))
            )
            dump(
                stream,
                {
                    "cell_id": cell,
                    "room": room,
                    "topic": topic,
                    "tier": "dense" if min(n_li, n_rd) >= 10 else "sparse",
                    "heldout_cell": bool(heldout),
                    "n_linkedin": n_li,
                    "n_reddit": n_rd,
                    "post_ids": post_ids[cell],
                    "domains": [domain],
                },
            )
    task_counts = Counter()
    streams = {
        s: (OUT / f"tasks.{s}.jsonl").open("w", encoding="utf-8")
        for s in ("train", "val", "test", "heldout")
    }
    for cell, room, topic, domain, heldout in db.execute(
        "SELECT v.cell,p.room,p.topic,p.domain,v.heldout FROM viable v JOIN posts p USING(cell) GROUP BY v.cell ORDER BY v.cell"
    ):
        target_train = post_ids[cell]["reddit"]["train"]
        for split in ("train", "val", "test", "heldout"):
            src_splits = ("val", "test") if split == "heldout" else (split,)
            ref_splits = ("val", "test") if split == "heldout" else (split,)
            sources = []
            for s in src_splits:
                sources.extend(
                    db.execute(
                        "SELECT pid,text FROM posts WHERE cell=? AND platform='linkedin' AND split=? ORDER BY pid",
                        (cell, s),
                    ).fetchall()
                )
            refs = [pid for s in ref_splits for pid in post_ids[cell]["reddit"][s]]
            if not sources or not refs:
                continue
            # One deterministic source task per cell controls the V3 evaluation scale.
            pid, text = min(
                sources,
                key=lambda x: hashlib.blake2b(
                    f"{SEED}:{split}:{x[0]}".encode(), digest_size=8
                ).digest(),
            )
            dump(
                streams[split],
                {
                    "task_id": f"{cell}::{pid}",
                    "cell_id": cell,
                    "room": room,
                    "topic": topic,
                    "domain": domain,
                    "split": split,
                    "source_platform": "linkedin",
                    "target_platform": "reddit",
                    "source_post_id": pid,
                    "source_text": text,
                    "target_reference_ids": refs,
                    "exemplar_ids": target_train,
                    "heldout_cell": bool(heldout),
                },
            )
            task_counts[split] += 1
    for stream in streams.values():
        stream.close()
    # heldout posts are materialized for convenience, matching the old harness.
    with (OUT / "posts.heldout.jsonl").open("w", encoding="utf-8") as out:
        for s in ("val", "test"):
            out.write((OUT / f"posts.{s}.jsonl").read_text(encoding="utf-8"))
    manifest = {
        "config": {
            "csv_path": str(V3 / "final_dataset_v3.csv"),
            "min_posts_per_platform": MIN_POSTS,
            "split_ratios": [0.7, 0.15, 0.15],
            "heldout_cell_frac": 0.15,
            "seed": SEED,
            "min_chars": 30,
            "max_chars": 8000,
            "split_unit": "post_id",
        },
        "direction": {"source": "linkedin", "target": "reddit"},
        "n_cells": db.execute("SELECT COUNT(*) FROM viable").fetchone()[0],
        "n_heldout_cells": db.execute("SELECT SUM(heldout) FROM viable").fetchone()[0],
        "counts": {
            "posts": {s: counts[f"posts_{s}"] for s in ("train", "val", "test")},
            "tasks": dict(task_counts),
        },
        "evaluation_source_tasks_per_cell": 1,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def training_record(row, prompt, part, extra=None):
    pid, cell, room, topic, domain, text, split = row
    record = {
        "post_id": pid,
        "cell_id": cell,
        "room": room,
        "topic": topic,
        "domain": domain,
        "platform": "reddit",
        "split": "train" if part in {"train", "dev"} else split,
        "prompt": prompt,
        "completion": text,
        "n_chars": len(text),
    }
    if extra:
        record.update(extra)
    return record


def write_training(db: sqlite3.Connection, profiles: dict[str, list[dict]]) -> dict:
    TRAINING.mkdir(parents=True, exist_ok=True)
    (TRAINING / "trait_profiles.json").write_text(
        json.dumps({"profiles": profiles}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    variants = ("target_lm", "target_lm_paired", "target_lm_trait")
    streams = {
        (v, s): (TRAINING / f"{v}.{s}.jsonl").open("w", encoding="utf-8")
        for v in variants
        for s in ("train", "dev", "test")
    }
    counts = defaultdict(Counter)
    samples = {}
    targets = defaultdict(list)
    query = "SELECT pid,cell,room,topic,domain,text,split FROM posts WHERE platform='reddit' AND split IS NOT NULL ORDER BY cell,pid"
    for row in db.execute(query):
        pid, cell, room, topic, domain, text, split = row
        part = (
            ("dev" if unit("v3-selection", "reddit", pid) < 0.15 else "train")
            if split == "train"
            else "test"
        )
        base = render_prompt(room=room, topic=topic, domain=domain, target_platform="reddit")
        trait = render_prompt(
            room=room,
            topic=topic,
            domain=domain,
            target_platform="reddit",
            traits=profiles[room],
        )
        dump(streams[("target_lm", part)], training_record(row, base, part))
        dump(
            streams[("target_lm_trait", part)],
            training_record(row, trait, part, {"traits": profiles[room]}),
        )
        counts["target_lm"][part] += 1
        counts["target_lm_trait"][part] += 1
        samples.setdefault(
            "target_lm_trait", training_record(row, trait, part, {"traits": profiles[room]})
        )
        targets[cell].append((row, part))
    # Exact per-cell TF-IDF retrieval against train-split LinkedIn sources.
    for index, (cell, items) in enumerate(sorted(targets.items()), 1):
        sources = db.execute(
            "SELECT pid,text FROM posts WHERE cell=? AND platform='linkedin' AND split='train' ORDER BY pid",
            (cell,),
        ).fetchall()
        if sources:
            vectorizer = TfidfVectorizer(sublinear_tf=True)
            source_matrix = vectorizer.fit_transform([text for _, text in sources])
            for start in range(0, len(items), 256):
                batch = items[start : start + 256]
                target_matrix = vectorizer.transform([row[5] for row, _ in batch])
                sims = target_matrix @ source_matrix.T
                for j, (row, part) in enumerate(batch):
                    sparse = sims.getrow(j)
                    best = int(sparse.indices[sparse.data.argmax()]) if sparse.nnz else 0
                    score = float(sparse.data.max()) if sparse.nnz else 0.0
                    source_id, source_text = sources[best]
                    prompt = render_prompt(
                        room=row[2],
                        topic=row[3],
                        domain=row[4],
                        target_platform="reddit",
                        source_text=source_text,
                        source_platform="linkedin",
                    )
                    dump(
                        streams[("target_lm_paired", part)],
                        training_record(
                            row,
                            prompt,
                            part,
                            {"source_post_id": source_id, "retrieval_cosine": score},
                        ),
                    )
                    counts["target_lm_paired"][part] += 1
        else:
            for row, part in items:
                prompt = render_prompt(
                    room=row[2], topic=row[3], domain=row[4], target_platform="reddit"
                )
                dump(
                    streams[("target_lm_paired", part)],
                    training_record(
                        row, prompt, part, {"source_post_id": None, "retrieval_cosine": None}
                    ),
                )
                counts["target_lm_paired"][part] += 1
        if index % 100 == 0:
            print(f"paired retrieval: {index}/{len(targets)} cells", flush=True)
    for stream in streams.values():
        stream.close()
    manifest = {
        "data_dir": str(OUT),
        "out_dir": str(TRAINING),
        "target_platform": "reddit",
        "seed": SEED,
        "selection": {
            "source": "train",
            "fraction": 0.15,
            "rule": "blake2b(v3-selection, seed, post_id)",
        },
        "prompt_template": "Audience: {room}\nDomain: {domain}\nTopic: {topic}\nPlatform: {platform}\n{content_block}Write a {platform} post from this audience about this topic.\n",
        "counts": {v: dict(counts[v]) for v in variants},
        "variants": list(variants),
        "split_policy": "post-level distribution modelling; authors may span partitions",
        "trait_policy": "Reddit profile; all dimensions; first two keywordTags in source order",
    }
    (TRAINING / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (TRAINING / "sample.target_lm_trait.json").write_text(
        json.dumps(samples["target_lm_trait"], indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TRAINING.mkdir(parents=True, exist_ok=True)
    db_path = V3 / "v3_build.sqlite"
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    audiences, profiles = traits()
    dropped = populate(db, audiences)
    harness = write_harness(db)
    training = write_training(db, profiles)
    print(
        json.dumps(
            {
                "dropped": dict(dropped),
                "harness": harness,
                "training_counts": training["counts"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    db.close()
    db_path.unlink()


if __name__ == "__main__":
    main()
