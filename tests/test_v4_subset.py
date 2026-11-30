"""V4 leakage, budgeting, selection, and execution-plan regression tests."""

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from transfer_eval.data.v4 import (
    STYLES,
    VARIANTS,
    check_budget,
    partition,
    render_v4,
    select_profile,
    token_ids,
)
from transfer_eval.transfer.v4_conditioning import V4Conditioner

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(
        f"v4_{name}", ROOT / "scripts/v4_subset" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tokenizer:
    def __call__(self, text, **_):
        return {
            "input_ids": list(range(len(text.split()))),
            "attention_mask": [1] * len(text.split()),
        }

    def apply_chat_template(self, messages, **_):
        return "BOS user " + messages[0]["content"] + " assistant"


def test_token_count_checks_ids_not_mapping_fields():
    tok = Tokenizer()
    assert len(token_ids(tok("one two three"))) == 3
    with pytest.raises(ValueError, match="budget"):
        check_budget(tok, "word " * 510)
    with pytest.raises(ValueError, match="budget"):
        check_budget(tok, "short", "word " * 256)
    assert check_budget(tok, "short", "word " * 255)["completion"] == 256


def test_trait_selection_round_robin_whole_descriptions():
    traits = {
        "room_traits_json": [
            dict(title="A", descriptions=["a first", "a second"]),
            dict(title="B", descriptions=["b first", "b second"]),
        ]
    }
    result = select_profile(traits, Tokenizer(), budget=9)
    assert [(s["trait_index"], s["description_index"]) for s in result["selections"]] == [
        (0, 0),
        (1, 0),
        (0, 1),
    ]
    assert "a second" in result["text"] and "b second" not in result["text"]
    with pytest.raises(ValueError, match="No complete"):
        select_profile(traits, Tokenizer(), budget=1)


def test_annotation_conflicts_excluded_independent_of_row_order(tmp_path):
    mod = module("build")
    rows = [
        dict(
            post_id="p",
            audience_type="A",
            domain="D",
            canonical_topic="T",
            platform="linkedin",
            aspects_present="[]",
        )
    ]
    rows += [dict(rows[0]), dict(rows[0], aspects_present='[{"label":"x","confidence":0.9}]')]
    rows += [dict(rows[0], post_id="q"), dict(rows[0], post_id="q")]
    outcomes = []
    for order in (rows, list(reversed(rows))):
        path = tmp_path / "annotations.csv"
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(order)
        records, conflicts, _ = mod.load_annotations(path)
        outcomes.append((records, conflicts))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][1] == {"p"} and set(outcomes[0][0]) == {"q"}


def test_retrieval_tie_uses_post_id():
    source, score = module("build").retrieve(
        {"text": "same topic"},
        [{"post_id": "z", "text": "same topic"}, {"post_id": "a", "text": "same topic"}],
    )
    assert source["post_id"] == "a"
    assert score == pytest.approx(1)


def test_audience_partition_is_stable():
    assert {partition("K 12 Teacher", str(i)) for i in range(100)} == {"test"}
    assert {partition("Venture Capitalist", str(i)) for i in range(100)} == {"test"}
    assert {partition("Startup Founder", str(i)) for i in range(100)} == {"train", "dev"}
    with pytest.raises(ValueError):
        partition("unselected", "p")


def test_aspect_training_separates_annotations_no_raw_text():
    prompt = render_v4(
        audience="A",
        domain="D",
        topic="T",
        variant="target_lm_aspect",
        source_aspects=[],
        target_aspects=[dict(label="target-only", confidence=0.96)],
    )
    assert "Source aspects:\nNo annotated aspects." in prompt
    assert "Target aspects:\n- target-only (1.0)" in prompt
    assert "source text" not in prompt


def test_inference_uses_exact_source_only(tmp_path):
    import hashlib

    task = SimpleNamespace(
        room="r",
        domain="D",
        topic="T",
        source_platform="linkedin",
        target_platform="reddit",
        source_post_id="p",
        source_text="actual raw input",
    )
    context = dict(
        schema="v4-source-context-1",
        sources={
            "p": dict(
                room="r",
                audience="A",
                domain="D",
                topic="T",
                text_sha256=hashlib.sha256(task.source_text.encode()).hexdigest(),
                aspects=[],
            )
        },
        linkedin_profiles={"r": "complete source description"},
    )
    path = tmp_path / "context.json"
    path.write_text(json.dumps(context))
    for variant in VARIANTS:
        for style in STYLES:
            prompt = V4Conditioner(path, variant, style).render(task)
            assert (task.source_text in prompt) == (style == "with_source")
            assert (
                "Target aspects" not in prompt
                and "Reddit audience behavior profile" not in prompt
            )
            if variant == "target_lm_aspect":
                assert "No annotated aspects." in prompt
            if variant == "target_lm_trait":
                assert "complete source description" in prompt
    a = V4Conditioner(path, "target_lm", "without_source").render(task)
    b = V4Conditioner(path, "target_lm_paired", "without_source").render(task)
    assert a == b
    task.source_post_id = "missing"
    with pytest.raises(KeyError):
        V4Conditioner(path, "target_lm_aspect", "without_source").render(task)


def test_plan_trains_four_adapters_reuses_for_eight_conditions(monkeypatch, capsys):
    mod = module("run")
    jobs = mod.plan()
    assert sum(j["stage"] == "train" for j in jobs) == 4
    generation = [j for j in jobs if j["stage"] == "generate"]
    assert len(generation) == 8
    assert len({j["adapter"] for j in generation}) == 4
    for job in jobs:
        if job["stage"] == "train":
            assert job["command"][job["command"].index("--max-length") + 1] == "768"
    monkeypatch.setattr(sys, "argv", ["run.py"])
    monkeypatch.setattr(
        mod.subprocess, "run", lambda *a, **kw: pytest.fail("Dry run launched a process")
    )
    mod.main()
    assert "No jobs launched" in capsys.readouterr().out


def test_comparisons_use_common_finite_cells_and_overlap_rule():
    mod = module("summarize")
    scores = {}
    for name in mod.SYSTEMS + mod.CONTROLS:
        for metric, score in (
            ("semantic", "source_similarity"),
            ("trm", "trm"),
            ("degeneracy", "failure_rate"),
        ):
            scores[f"{name}.{metric}"] = {"a": {score: 1.0}, "b": {score: 2.0}}
    scores[f"{mod.SYSTEMS[0]}.trm"]["b"]["trm"] = float("nan")
    report = dict(
        embedding_space={"model": "google/embeddinggemma-300m", "dim": 512}, per_cell=scores
    )
    result = mod.summarize(report)
    assert result["comparisons"]["trm.trm"]["common_system_cells"] == ["a"]
    assert all(not r["resolved"] for r in result["resolution"])
    assert all(v["n_cells"] == 1 for v in result["comparisons"]["trm.trm"]["columns"].values())


def test_preparation_end_to_end_and_audit(tmp_path, monkeypatch):
    from transfer_eval.data.v4 import TEST_AUDIENCES, TRAIN_AUDIENCES

    build = module("build")
    release, out = tmp_path / "release", tmp_path / "prepared"
    (release / "traits").mkdir(parents=True)
    (release / "aspects_v4").mkdir()
    rows, annotations = [], []
    for audience in TRAIN_AUDIENCES + TEST_AUDIENCES:
        for platform in ("linkedin", "reddit"):
            profile = dict(
                room_traits_json=[
                    dict(title="Trait", descriptions=["A complete behavior description."])
                ]
            )
            (release / "traits" / f"{build.slug(audience)}-{platform}.json").write_text(
                json.dumps(profile)
            )
            for topic in ("topic one", "topic two"):
                quotas = {"test": 24} if audience in TEST_AUDIENCES else {"train": 42, "dev": 6}
                counts = dict.fromkeys(quotas, 0)
                index = 0
                while counts != quotas:
                    pid = f"{audience}:{platform}:{topic}:{index}"
                    index += 1
                    part = partition(audience, pid)
                    if counts[part] >= quotas[part]:
                        continue
                    counts[part] += 1
                    row = dict(
                        post_id=pid,
                        audience_type=audience,
                        platform=platform,
                        canonical_topic=topic,
                        domain="Domain",
                        post_text=f"Authentic post about {topic} by {audience} on {platform}, id {index}.",
                    )
                    rows.append(row)
                    annotations.append(
                        {k: v for k, v in row.items() if k != "post_text"}
                        | {"aspects_present": '[{"label":"relevance","confidence":0.95}]'}
                    )
    for path, records in (
        (release / "final_dataset_v4.csv", rows),
        (release / "aspects_v4/pass3_audience_attributions_v4.csv", annotations),
    ):
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    tok = Tokenizer()
    tok.init_kwargs = {}
    build.prepare(release, out, tok)
    monkeypatch.setitem(sys.modules, "build", build)
    result = module("audit").audit(out, tok)
    assert result == dict(
        status="passed", posts=960, test_inputs=96, inference_prompts=768, training_variants=4
    )
    with pytest.raises(FileExistsError):
        build.prepare(release, out, tok)


def test_loreft_truncates_overlong_completions_and_records_it():
    """Completions beyond the budget are truncated and flagged, never silently.

    The four-platform run relies on this. Method-comparison posts are selected to fit
    the budget, so they are never truncated.
    """
    from transfer_eval.methods.loreft.train import encode

    tok = Tokenizer()
    tok.eos_token_id = 0
    row = dict(post_id="p", prompt="short", completion="token " * 256)
    assert encode(tok, row, 768, 512, preserve_prompt=True, completion_budget=256)["truncated"]
    assert encode(tok, row, 768, 512, completion_budget=256)["truncated"]
    fits = dict(post_id="q", prompt="short", completion="token " * 10)
    assert not encode(tok, fits, 768, 512, preserve_prompt=True, completion_budget=256)["truncated"]