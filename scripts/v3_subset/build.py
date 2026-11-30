"""Freeze two balanced 960-post V3 studies without changing existing datasets."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from transfer_eval.data.build_training import TARGET_LM_PROMPT, render_prompt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data_v3/subset_study"
SEED = 20260722
PLATFORMS = ("linkedin", "reddit", "quora", "twitter")
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_trait_full", "target_lm_trait_short")


def digest(namespace, value):
    return int.from_bytes(
        hashlib.blake2b(f"{SEED}:{namespace}:{value}".encode(), digest_size=8).digest(), "big"
    )


def partition(pid):
    value = digest("post-split", pid) / 2**64
    if value >= 0.85:
        return "test"
    if value >= 0.70:
        return "val"
    return "dev" if digest("train-dev", pid) / 2**64 < 0.15 else "train"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    )


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_profiles():
    profiles, sources = {}, {}
    for path in sorted((ROOT / "data_v3/index/subpopulation_index").glob("*.json")):
        if path.name.startswith("_"):
            continue
        data = json.loads(path.read_text())
        by = data.get("traits", {}).get("by_platform", {})
        if all(by.get(p, {}).get("traits") for p in PLATFORMS):
            profiles[data["audience_type"]] = (data["slug"], by)
            sources[str(path.relative_to(ROOT))] = sha(path)
    return profiles, sources


def trait_text(profile, short):
    if not short:
        return json.dumps(profile, ensure_ascii=False, sort_keys=True, indent=2)
    return "\n\n".join(
        t["title"]
        + "\nKeywords: "
        + "; ".join(t["keywordTags"])
        + "\n"
        + "\n".join(t["descriptions"][:2])
        for t in profile["traits"]
    )


def main():
    profiles, profile_sources = load_profiles()
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct", local_files_only=True
    )
    pools = defaultdict(list)
    seen_ids, seen_text = set(), set()
    counts = Counter()
    csv.field_size_limit(sys.maxsize)
    csv_path = ROOT / "data_v3/final_dataset_v3.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            counts["csv_rows"] += 1
            audience, platform = row["audience_type"].strip(), row["platform"].strip().lower()
            if audience not in profiles or platform not in PLATFORMS:
                continue
            pid, text, topic = (
                row["post_id"].strip(),
                row["post_text"].strip(),
                row["canonical_topic"].strip(),
            )
            if not pid or not topic or not 30 <= len(text) <= 1600:
                counts["filtered"] += 1
                continue
            text_hash = hashlib.sha256(" ".join(text.split()).encode()).digest()
            if pid in seen_ids or text_hash in seen_text:
                counts["duplicate"] += 1
                continue
            seen_ids.add(pid)
            seen_text.add(text_hash)
            part = partition(pid)
            key = (audience, topic, platform, part)
            rank = digest("subset-post", pid)
            heap = pools[key]
            # Retain backup candidates before applying the token-length limit.
            if len(heap) >= 96 and rank >= -heap[0][0]:
                continue
            record = dict(
                post_id=pid,
                room=profiles[audience][0],
                room_raw=audience,
                topic=topic,
                platform=platform,
                domain=row["domain"].strip(),
                text=text,
                split="train" if part == "dev" else part,
                n_chars=len(text),
                selection_partition=part,
            )
            item = (-rank, pid, record)
            if len(heap) < 96:
                heapq.heappush(heap, item)
            else:
                heapq.heapreplace(heap, item)
    print("CSV scan complete", dict(counts), flush=True)
    # Token filtering is independent of any outcome metric.
    candidates = {}
    for key, heap in sorted(pools.items()):
        candidates[key] = [
            r
            for _, _, r in sorted(heap, reverse=True)
            if len(tokenizer.encode(r["text"], add_special_tokens=False)) <= 512
        ]
    quotas = {
        "linkedin_reddit": {"train": 24, "dev": 4, "val": 6, "test": 6},
        "four_platform": {"train": 12, "dev": 2, "val": 3, "test": 3},
    }
    topics = defaultdict(list)
    for audience, topic in sorted({k[:2] for k in candidates}):
        if all(
            len(candidates.get((audience, topic, p, s), [])) >= n
            for arm, q in quotas.items()
            for p in (PLATFORMS if arm == "four_platform" else PLATFORMS[:2])
            for s, n in q.items()
        ):
            topics[audience].append(topic)
    chosen = []
    for audience in sorted(profiles):
        eligible = sorted(
            topics[audience], key=lambda t: digest("subset-cell", audience + "::" + t)
        )
        if len(eligible) < 2:
            raise RuntimeError(f"Not enough eligible cells for {audience}: {len(eligible)}")
        chosen.extend((audience, t) for t in eligible[:2])
    manifest = dict(
        seed=SEED,
        original_posts=json.loads((ROOT / "data/manifest.json").read_text())["n_posts"],
        selected_cells=chosen,
        eligible_cells={a: len(t) for a, t in topics.items()},
        csv_counts=dict(counts),
        source_csv_sha256=sha(csv_path),
        trait_sources=profile_sources,
        policy="Six audiences with complete four-platform traits; two hash-ranked eligible topics per audience. Post-ID hash assigns 70/15/15 split and an independent train-only 15% dev partition. Hash-ranked posts fill fixed quotas; no post is reassigned to fill a quota. Freeze this manifest for corpus updates.",
        filters="30–1600 characters, at most 512 Llama tokens, globally deduplicated normalized whitespace text and post ID",
        traits_caveat="Supplied aggregate profiles may have been inferred from the full corpus, including evaluation posts. This is supplied-profile conditioning, not independently held-out trait estimation.",
        arms={},
    )
    for arm, q in quotas.items():
        platforms = PLATFORMS if arm == "four_platform" else PLATFORMS[:2]
        posts = []
        for audience, topic in chosen:
            cid = (
                profiles[audience][0]
                + "::"
                + hashlib.blake2b(topic.encode(), digest_size=6).hexdigest()
            )
            for p in platforms:
                for part, n in q.items():
                    for r in candidates[(audience, topic, p, part)][:n]:
                        posts.append(dict(r, cell_id=cid))
        posts.sort(key=lambda r: r["post_id"])
        base = OUT / arm
        write_rows(base / "selected_posts.jsonl", posts)
        by_cell = defaultdict(list)
        for r in posts:
            by_cell[r["cell_id"]].append(r)
        targets = [
            r
            for r in posts
            if r["platform"] in (platforms if arm == "four_platform" else ("reddit",))
            and r["selection_partition"] in ("train", "dev")
        ]
        render_profiles = {
            v: {
                f"{profiles[a][0]}::{p}": trait_text(profiles[a][1][p], v.endswith("short"))
                for a in profiles
                for p in platforms
            }
            for v in VARIANTS[2:]
        }
        for v, pr in render_profiles.items():
            write_json(base / "training" / f"{v}.profiles.json", {"profiles": pr})
        records = defaultdict(list)
        token_audit = defaultdict(list)
        for target in targets:
            pool = [
                r
                for r in by_cell[target["cell_id"]]
                if r["platform"] != target["platform"] and r["selection_partition"] == "train"
            ]
            # Pick a source platform deterministically, then retrieve within it.
            source_platforms = sorted({r["platform"] for r in pool})
            source_platform = source_platforms[
                digest("paired-platform", target["post_id"]) % len(source_platforms)
            ]
            pool = [r for r in pool if r["platform"] == source_platform]
            vectorizer = TfidfVectorizer(sublinear_tf=True)
            matrix = vectorizer.fit_transform([r["text"] for r in pool])
            scores = (vectorizer.transform([target["text"]]) @ matrix.T).toarray()[0]
            source = pool[int(scores.argmax())]
            for variant in VARIANTS:
                prompt = render_prompt(
                    room=target["room"],
                    topic=target["topic"],
                    domain=target["domain"],
                    target_platform=target["platform"],
                    source_text=source["text"] if variant == "target_lm_paired" else None,
                    source_platform=source_platform,
                    traits=render_profiles.get(variant, {}).get(
                        f"{target['room']}::{target['platform']}"
                    ),
                )
                record = {
                    k: target[k]
                    for k in (
                        "post_id",
                        "cell_id",
                        "room",
                        "topic",
                        "domain",
                        "platform",
                        "split",
                    )
                }
                record.update(prompt=prompt, completion=target["text"])
                if variant == "target_lm_paired":
                    record.update(
                        source_post_id=source["post_id"],
                        source_platform=source_platform,
                        retrieval_cosine=float(scores.max()),
                    )
                records[(variant, target["selection_partition"])].append(record)
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], add_generation_prompt=True
                )
                if len(ids) > 7680:
                    raise RuntimeError("Prompt exceeds frozen budget")
                token_audit[variant].append(len(ids))
        for (v, part), rows in records.items():
            write_rows(base / "training" / f"{v}.{part}.jsonl", rows)
        write_json(
            base / "training/manifest.json",
            dict(
                prompt_template=TARGET_LM_PROMPT,
                selection={"source": "train"},
                variants=list(VARIANTS),
                counts={
                    v: {s: len(records[(v, s)]) for s in ("train", "dev")} for v in VARIANTS
                },
                prompt_tokens={
                    v: {"min": min(x), "max": max(x)} for v, x in token_audit.items()
                },
                paired_policy="Hash-selected non-target source platform; same-cell word TF-IDF nearest optimization-train post. Not aligned translations.",
            ),
        )
        directions = (
            [(s, t) for s in platforms for t in platforms if s != t]
            if arm == "four_platform"
            else [("linkedin", "reddit")]
        )
        for source, target in directions:
            directory = base / "directions" / f"{source}_to_{target}"
            for split in ("train", "val", "test", "heldout"):
                write_rows(
                    directory / f"posts.{split}.jsonl",
                    [
                        r
                        for r in posts
                        if r["split"] == split
                        or (split == "heldout" and r["split"] in ("val", "test"))
                    ],
                )
            cells = []
            tasks = []
            for cid, rs in sorted(by_cell.items()):
                post_ids = {
                    p: {
                        s: [r["post_id"] for r in rs if r["platform"] == p and r["split"] == s]
                        for s in ("train", "val", "test")
                    }
                    for p in platforms
                }
                cells.append(
                    dict(
                        cell_id=cid,
                        room=rs[0]["room"],
                        topic=rs[0]["topic"],
                        tier="dense",
                        heldout_cell=False,
                        n_linkedin=sum(r["platform"] == "linkedin" for r in rs),
                        n_reddit=sum(r["platform"] == "reddit" for r in rs),
                        post_ids=post_ids,
                        domains=[rs[0]["domain"]],
                    )
                )
                for r in rs:
                    if r["platform"] == source and r["split"] in ("val", "test"):
                        tasks.append(
                            dict(
                                task_id=f"{source}_to_{target}::{r['post_id']}",
                                cell_id=cid,
                                room=r["room"],
                                topic=r["topic"],
                                domain=r["domain"],
                                split="heldout",
                                source_platform=source,
                                target_platform=target,
                                source_post_id=r["post_id"],
                                source_text=r["text"],
                                target_reference_ids=post_ids[target]["val"]
                                + post_ids[target]["test"],
                                exemplar_ids=post_ids[target]["train"],
                                heldout_cell=False,
                            )
                        )
            write_rows(directory / "cells.jsonl", cells)
            write_rows(directory / "tasks.heldout.jsonl", tasks)
            write_json(
                directory / "manifest.json",
                dict(
                    direction={"source": source, "target": target},
                    n_posts=len(posts),
                    n_cells=len(cells),
                    n_tasks=len(tasks),
                    seed=SEED,
                ),
            )
        manifest["arms"][arm] = dict(
            n_posts=len(posts),
            platform_counts=dict(Counter(r["platform"] for r in posts)),
            partition_counts=dict(Counter(r["selection_partition"] for r in posts)),
            n_train=sum(r["selection_partition"] == "train" for r in targets),
            n_dev=sum(r["selection_partition"] == "dev" for r in targets),
            directions=[f"{s}_to_{t}" for s, t in directions],
            quotas=q,
        )
    manifest["files"] = {
        str(p.relative_to(OUT)): sha(p)
        for p in sorted(OUT.rglob("*.json*"))
        if p != OUT / "manifest.json"
    }
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps(manifest["arms"], indent=2))


if __name__ == "__main__":
    main()
