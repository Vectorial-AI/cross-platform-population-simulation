"""Audit the frozen data, train-only retrieval, trait fidelity, and token budgets."""

import json
from pathlib import Path

from build import OUT, VARIANTS, load_profiles, partition, sha, trait_text
from transformers import AutoTokenizer

from transfer_eval.data.schema import CellRecord, PostRecord, TransferTask
from transfer_eval.methods.loreft.train import encode, load_records
from transfer_eval.transfer.conditioning import InferenceConditioner


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        assert sha(OUT / name) == expected, name
    profiles, _ = load_profiles()
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct", local_files_only=True
    )
    audit = {}
    assignments = {}
    for arm in manifest["arms"]:
        base = OUT / arm
        posts = {r["post_id"]: r for r in rows(base / "selected_posts.jsonl")}
        assert len(posts) == 960
        assert len({" ".join(r["text"].split()) for r in posts.values()}) == 960
        for r in posts.values():
            PostRecord.model_validate(r)
            assert partition(r["post_id"]) == r["selection_partition"]
            assert (
                assignments.setdefault(r["post_id"], r["selection_partition"])
                == r["selection_partition"]
            )
        train_manifest = json.loads((base / "training/manifest.json").read_text())
        target_sets = {}
        max_train = 0
        max_inference = 0
        for variant in VARIANTS:
            for part in ("train", "dev"):
                records = load_records(
                    base / "training" / f"{variant}.{part}.jsonl",
                    "train",
                    train_manifest["prompt_template"],
                )
                actual = {r["post_id"] for r in records}
                expected = {
                    pid
                    for pid, r in posts.items()
                    if r["selection_partition"] == part
                    and (arm == "four_platform" or r["platform"] == "reddit")
                }
                assert actual == expected
                target_sets.setdefault(part, actual)
                assert target_sets[part] == actual
                for r in records:
                    assert r["completion"] == posts[r["post_id"]]["text"]
                    if variant == "target_lm_paired":
                        source = posts[r["source_post_id"]]
                        assert source["selection_partition"] == "train"
                        assert (
                            source["platform"] != r["platform"]
                            and source["cell_id"] == r["cell_id"]
                        )
                        assert source["text"] in r["prompt"]
                    if "trait" in variant:
                        audience = posts[r["post_id"]]["room_raw"]
                        assert (
                            trait_text(
                                profiles[audience][1][r["platform"]], variant.endswith("short")
                            )
                            in r["prompt"]
                        )
                    encoded = encode(
                        tokenizer, r, 8192, 7679, preserve_prompt=True, completion_budget=513
                    )
                    assert not encoded["truncated"]
                    max_train = max(max_train, len(encoded["input_ids"]))
            assert target_sets["train"].isdisjoint(target_sets["dev"])
        direction_counts = {}
        for directory in sorted((base / "directions").iterdir()):
            for r in rows(directory / "cells.jsonl"):
                CellRecord.model_validate(r)
            tasks = [
                TransferTask.model_validate(r) for r in rows(directory / "tasks.heldout.jsonl")
            ]
            direction_counts[directory.name] = len(tasks)
            for task in tasks:
                assert posts[task.source_post_id]["split"] in ("val", "test")
                assert len(task.target_reference_ids) >= 4
                for pid in task.target_reference_ids:
                    assert (
                        posts[pid]["split"] in ("val", "test")
                        and posts[pid]["platform"] == task.target_platform
                        and posts[pid]["cell_id"] == task.cell_id
                    )
                for pid in task.exemplar_ids:
                    assert (
                        posts[pid]["split"] == "train"
                        and posts[pid]["platform"] == task.target_platform
                        and posts[pid]["cell_id"] == task.cell_id
                    )
            for variant in VARIANTS:
                conditioner = InferenceConditioner(
                    mode="trait_source" if "trait" in variant else "source",
                    trait_profile_file=base / "training" / f"{variant}.profiles.json"
                    if "trait" in variant
                    else None,
                )
                for task in tasks:
                    prompt = conditioner.render(task)
                    length = len(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}], add_generation_prompt=True
                        )
                    )
                    assert length + 512 <= 8192
                    max_inference = max(max_inference, length + 512)
        audit[arm] = dict(
            posts=len(posts),
            training_targets=len(target_sets["train"]),
            development_targets=len(target_sets["dev"]),
            cells=12,
            max_training_sequence_tokens=max_train,
            max_inference_sequence_tokens_including_512_generation=max_inference,
            tasks=direction_counts,
        )
    output = Path(__file__).resolve().parents[2] / "runs/v3-subset-study/data-audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
