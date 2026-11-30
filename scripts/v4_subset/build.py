"""Prepare and audit V4 inputs on CPU. Never train, generate, or evaluate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from transfer_eval.data.build_training import TARGET_LM_PROMPT
from transfer_eval.data.schema import TransferTask
from transfer_eval.data.v4 import (
    BASE_MODEL,
    SEED,
    STYLES,
    TEST_AUDIENCES,
    TRAIN_AUDIENCES,
    VARIANTS,
    check_budget,
    count_text,
    digest,
    partition,
    render_v4,
    select_profile,
)
from transfer_eval.transfer.v4_conditioning import V4Conditioner

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data_v4/subset_study"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    )


def slug(audience):
    return audience.lower().replace(" ", "-")


def load_annotations(path):
    records, signatures, conflicts = {}, {}, set()
    repeated = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pid = row["post_id"].strip()
            aspects = json.loads(row["aspects_present"])
            # Annotation order has no scientific meaning. Canonicalize before comparing.
            aspects = sorted(aspects, key=lambda a: (a["label"], float(a["confidence"])))
            for a in aspects:
                if not isinstance(a["label"], str) or not 0 <= float(a["confidence"]) <= 1:
                    raise ValueError(f"Invalid annotation: {pid}")
            record = {
                k: row[k].strip()
                for k in ("audience_type", "domain", "canonical_topic", "platform")
            }
            record["aspects"] = aspects
            signature = json.dumps(record, sort_keys=True)
            if pid in signatures:
                if signatures[pid] != signature:
                    conflicts.add(pid)
                else:
                    repeated += 1
            else:
                signatures[pid] = signature
                records[pid] = record
    for pid in conflicts:
        records.pop(pid, None)
    return records, conflicts, repeated


def retrieve(target, pool):
    pool = sorted(pool, key=lambda r: r["post_id"])
    vectorizer = TfidfVectorizer(sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform([r["text"] for r in pool])
        scores = (vectorizer.transform([target["text"]]) @ matrix.T).toarray()[0]
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return pool[0], 0.0
    index = int(scores.argmax())
    return pool[index], float(scores[index])


def prepare(release, out, tokenizer):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite frozen study: {out}; choose a fresh --out"
        )
    annotations_path = release / "aspects_v4/pass3_audience_attributions_v4.csv"
    annotations, conflicts, repeated = load_annotations(annotations_path)
    print(
        f"Annotations: {len(annotations)} usable IDs; {len(conflicts)} conflicting IDs excluded",
        flush=True,
    )
    profiles, profile_sources = {}, {}
    for audience in TRAIN_AUDIENCES + TEST_AUDIENCES:
        for platform in ("linkedin", "reddit"):
            path = release / "traits" / f"{slug(audience)}-{platform}.json"
            profiles[f"{slug(audience)}::{platform}"] = select_profile(
                json.loads(path.read_text()), tokenizer
            )
            profile_sources[str(path.relative_to(release))] = sha(path)
    counts = Counter()
    posts_by_id, bad_ids = {}, set()
    csv.field_size_limit(sys.maxsize)
    csv_path = release / "final_dataset_v4.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            counts["csv_rows"] += 1
            audience, platform, pid = (
                row["audience_type"].strip(),
                row["platform"].strip(),
                row["post_id"].strip(),
            )
            if audience not in TRAIN_AUDIENCES + TEST_AUDIENCES or platform not in (
                "linkedin",
                "reddit",
            ):
                continue
            if pid not in annotations:
                counts["missing_or_conflicting_annotation"] += 1
                continue
            a = annotations[pid]
            if any(
                a[k] != row[k].strip()
                for k in ("audience_type", "domain", "canonical_topic", "platform")
            ):
                bad_ids.add(pid)
                continue
            if platform == "reddit" and not a["aspects"]:
                counts["empty_reddit_annotation"] += 1
                continue
            text, topic = row["post_text"].strip(), row["canonical_topic"].strip()
            if not pid or not topic or not 30 <= len(text) <= 1600:
                counts["length_or_missing_fields"] += 1
                continue
            part = partition(audience, pid)
            record = dict(
                post_id=pid,
                room=slug(audience),
                room_raw=audience,
                platform=platform,
                domain=row["domain"].strip(),
                topic=topic,
                text=text,
                n_chars=len(text),
                split={"dev": "val"}.get(part, part),
                selection_partition=part,
                aspects=a["aspects"],
            )
            if pid in posts_by_id and posts_by_id[pid] != record:
                bad_ids.add(pid)
            else:
                posts_by_id[pid] = record
    print(
        f"Corpus scanned: {counts['csv_rows']} rows; {len(posts_by_id)} candidates", flush=True
    )
    pools = defaultdict(list)
    seen_text = set()
    for pid, record in sorted(posts_by_id.items()):
        if pid in bad_ids:
            continue
        normalized = " ".join(record["text"].split())
        if normalized in seen_text:
            counts["duplicate_text"] += 1
            continue
        seen_text.add(normalized)
        if count_text(tokenizer, record["text"]) + 1 > 256:
            counts["completion_token_filter"] += 1
            continue
        pools[
            (
                record["room_raw"],
                record["topic"],
                record["platform"],
                record["selection_partition"],
            )
        ].append(record)
    for pool in pools.values():
        pool.sort(key=lambda r: (digest("subset-post", r["post_id"]), r["post_id"]))
    chosen, posts = [], []
    eligible_counts = {}
    for audience in TRAIN_AUDIENCES + TEST_AUDIENCES:
        quotas = {"test": 24} if audience in TEST_AUDIENCES else {"train": 42, "dev": 6}
        topics = {k[1] for k in pools if k[0] == audience}
        eligible = [
            t
            for t in topics
            if all(
                len(pools[(audience, t, p, s)]) >= n
                for p in ("linkedin", "reddit")
                for s, n in quotas.items()
            )
        ]
        eligible.sort(key=lambda t: (digest("subset-cell", audience + "::" + t), t))
        eligible_counts[audience] = len(eligible)
        if len(eligible) < 2:
            raise ValueError(
                f"{audience}: only {len(eligible)} eligible topics; partitions will not be reassigned"
            )
        for topic in eligible[:2]:
            chosen.append([audience, topic])
            cid = (
                slug(audience)
                + "::"
                + hashlib.blake2b(topic.encode(), digest_size=6).hexdigest()
            )
            for p in ("linkedin", "reddit"):
                for s, n in quotas.items():
                    posts.extend(
                        dict(r, cell_id=cid) for r in pools[(audience, topic, p, s)][:n]
                    )
    posts.sort(key=lambda r: r["post_id"])
    by_cell = defaultdict(list)
    for r in posts:
        by_cell[r["cell_id"]].append(r)
    records, budgets = defaultdict(list), defaultdict(list)
    for target in posts:
        if target["platform"] != "reddit" or target["selection_partition"] == "test":
            continue
        pool = [
            r
            for r in by_cell[target["cell_id"]]
            if r["platform"] == "linkedin" and r["selection_partition"] == "train"
        ]
        source, cosine = retrieve(target, pool)
        for variant in VARIANTS:
            prompt = render_v4(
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
            budgets[variant].append(check_budget(tokenizer, prompt, target["text"]))
            record = {
                k: target[k]
                for k in ("post_id", "cell_id", "room", "topic", "domain", "platform", "split")
            }
            record.update(prompt=prompt, completion=target["text"], training_variant=variant)
            if variant in ("target_lm_paired", "target_lm_aspect"):
                record.update(
                    source_post_id=source["post_id"],
                    retrieval_cosine=cosine,
                    source_platform="linkedin",
                )
            records[(variant, target["selection_partition"])].append(record)
    # Assemble everything before writing: a budget failure cannot leave a runnable manifest.
    tasks, cells = [], []
    for cid, rows in sorted(by_cell.items()):
        ids = {
            p: {
                s: [r["post_id"] for r in rows if r["platform"] == p and r["split"] == s]
                for s in ("train", "val", "test")
            }
            for p in ("linkedin", "reddit")
        }
        cells.append(
            dict(
                cell_id=cid,
                room=rows[0]["room"],
                topic=rows[0]["topic"],
                tier="dense",
                heldout_cell=bool(ids["reddit"]["test"]),
                post_ids=ids,
                n_linkedin=sum(r["platform"] == "linkedin" for r in rows),
                n_reddit=sum(r["platform"] == "reddit" for r in rows),
                domains=sorted({r["domain"] for r in rows}),
            )
        )
        for source in rows:
            if source["platform"] == "linkedin" and source["split"] == "test":
                tasks.append(
                    dict(
                        task_id=f"linkedin_to_reddit::{source['post_id']}",
                        cell_id=cid,
                        room=source["room"],
                        domain=source["domain"],
                        topic=source["topic"],
                        split="test",
                        source_platform="linkedin",
                        target_platform="reddit",
                        source_post_id=source["post_id"],
                        source_text=source["text"],
                        exemplar_ids=[],
                        target_reference_ids=ids["reddit"]["test"],
                        heldout_cell=True,
                    )
                )
    context = dict(
        schema="v4-source-context-1",
        sources={
            r["post_id"]: dict(
                room=r["room"],
                audience=r["room_raw"],
                topic=r["topic"],
                domain=r["domain"],
                aspects=r["aspects"],
                text_sha256=hashlib.sha256(r["text"].encode()).hexdigest(),
            )
            for r in posts
            if r["platform"] == "linkedin" and r["split"] == "test"
        },
        linkedin_profiles={
            slug(a): profiles[f"{slug(a)}::linkedin"]["text"]
            for a in TRAIN_AUDIENCES + TEST_AUDIENCES
        },
    )
    # Inference is checked with the runtime renderer, using a temporary context file.
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        context_file = Path(directory) / "context.json"
        write_json(context_file, context)
        inference_rows = []
        for variant in VARIANTS:
            for style in STYLES:
                conditioner = V4Conditioner(context_file, variant, style)
                for task in tasks:
                    prompt = conditioner.render(TransferTask(**task))
                    budget = check_budget(tokenizer, prompt)
                    budgets[f"{variant}.{style}"].append(budget)
                    inference_rows.append(
                        dict(
                            task_id=task["task_id"],
                            variant=variant,
                            style=style,
                            prompt=prompt,
                            token_counts=budget,
                        )
                    )
    write_rows(out / "selected_posts.jsonl", posts)
    write_json(out / "profile_selection.json", profiles)
    write_json(out / "source_context.json", context)
    write_rows(out / "inference_prompts.jsonl", inference_rows)
    write_json(out / "excluded_annotation_ids.json", sorted(conflicts))
    for (v, part), rows in records.items():
        write_rows(out / "training" / f"{v}.{part}.jsonl", rows)
    write_json(
        out / "training/manifest.json",
        dict(
            prompt_template=TARGET_LM_PROMPT,
            selection={"source": "val"},
            variants=list(VARIANTS),
            counts={v: {s: len(records[v, s]) for s in ("train", "dev")} for v in VARIANTS},
            dev_policy="Hash-selected development posts from training audiences only; not part of scoring.",
        ),
    )
    for split in ("train", "val", "test"):
        write_rows(
            out / "evaluation" / f"posts.{split}.jsonl",
            [r for r in posts if r["split"] == split],
        )
    write_rows(out / "evaluation/tasks.test.jsonl", tasks)
    write_rows(out / "evaluation/cells.jsonl", cells)
    write_json(
        out / "evaluation/manifest.json",
        dict(n_posts=len(posts), n_tasks=len(tasks), n_cells=len(cells), seed=SEED),
    )
    audit = dict(
        n_posts=len(posts),
        partition_counts=dict(Counter(r["selection_partition"] for r in posts)),
        platform_counts=dict(Counter(r["platform"] for r in posts)),
        n_test_inputs=len(tasks),
        outputs_per_condition=len(tasks) * 4,
        total_system_outputs=len(tasks) * 4 * len(VARIANTS) * len(STYLES),
        prompt_budgets={
            k: {
                "max_prompt": max(x["prompt"] for x in vals),
                "max_completion": max(x["completion"] for x in vals),
                "n": len(vals),
            }
            for k, vals in budgets.items()
        },
        profile_description_counts={k: len(v["selections"]) for k, v in profiles.items()},
    )
    write_json(out / "data_audit.json", audit)
    manifest = dict(
        schema="v4-audience-holdout-1",
        seed=SEED,
        training_seed=17,
        base_model=BASE_MODEL,
        train_audiences=list(TRAIN_AUDIENCES),
        test_audiences=list(TEST_AUDIENCES),
        selected_cells=chosen,
        eligible_topic_counts=eligible_counts,
        csv_counts=dict(counts),
        annotation_conflicting_ids=len(conflicts),
        annotation_identical_repeats=repeated,
        corpus_conflicting_or_mismatched_ids=len(bad_ids),
        source_files={
            "final_dataset_v4.csv": sha(csv_path),
            str(annotations_path.relative_to(release)): sha(annotations_path),
            **profile_sources,
        },
        tokenizer=dict(name=BASE_MODEL, revision=tokenizer.init_kwargs.get("_commit_hash")),
        target_control="Samples scored test reference pool; overlap is intentional calibration.",
        supplied_information_caveat="Profiles and aspect definitions may derive from the full upstream corpus; audience holdout applies to model optimization and development only.",
        files={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    write_json(out / "manifest.json", manifest)
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "data_v4")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    prepare(args.release, args.out, tokenizer)


if __name__ == "__main__":
    main()
