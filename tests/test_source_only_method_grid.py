"""Pin the corrected experiment's information boundaries and profile fallback."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/v4_subset/source_only_protocol.py"
SPEC = importlib.util.spec_from_file_location("source_only_protocol_test", PATH)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


def test_random_pair_is_train_only_same_cell_and_order_independent():
    target = dict(post_id="test-target", cell_id="a::t", platform="reddit")
    pool = [
        dict(post_id=str(i), cell_id="a::t", platform="linkedin", selection_partition="train")
        for i in range(20)
    ]
    pool += [
        dict(post_id="leak", cell_id="a::t", platform="linkedin", selection_partition="test"),
        dict(
            post_id="wrong-cell",
            cell_id="b::t",
            platform="linkedin",
            selection_partition="train",
        ),
    ]
    source = protocol.choose_source(target, pool)
    assert source == protocol.choose_source(target, list(reversed(pool)))
    assert source["post_id"] not in {"leak", "wrong-cell"}
    with pytest.raises(ValueError):
        protocol.choose_source(target, pool[-2:])


def test_fallback_retains_every_trait_keyword_and_two_complete_descriptions():
    traits = [
        dict(
            title=f"Title {i}",
            keywordTags=[f"keyword {i} a", f"keyword {i} b"],
            descriptions=[
                f"First complete sentence {i}.",
                f"Second complete sentence {i}.",
                f"Third excluded sentence {i}.",
            ],
        )
        for i in range(7)
    ]
    text = protocol.fallback_profile(dict(room_traits_json=traits))
    for trait in traits:
        assert trait["title"] in text
        assert all(tag in text for tag in trait["keywordTags"])
        assert all(description in text for description in trait["descriptions"][:2])
        assert trait["descriptions"][2] not in text


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return {"input_ids": text.split()}


def source():
    return dict(
        post_id="source",
        room_raw="Audience",
        domain="Domain",
        topic="Topic",
        platform="linkedin",
        text="SOURCE TEXT SENTINEL",
        aspects=[dict(label=f"aspect-{i}", confidence=0.92345) for i in range(9)],
    )


def test_aspects_all_present_without_target_or_source_text():
    text, metadata = protocol.render(
        Tokenizer(), source(), "reddit", "target_lm_aspect", False, None
    )
    assert all(f"aspect-{i}" in text for i in range(9))
    assert "SOURCE TEXT SENTINEL" not in text
    assert "Target aspects:" not in text
    assert metadata["n_source_aspects"] == 9
    assert metadata["target_annotations_in_prompt"] is False


def test_full_profile_then_exact_fallback_and_never_silent_truncation():
    profile = dict(
        room_traits_json=[
            dict(
                title="Trait",
                keywordTags=["one", "two"],
                descriptions=["first", "second", "third"],
            )
        ]
    )
    text, metadata = protocol.render(
        Tokenizer(), source(), "reddit", "target_lm_trait", True, profile
    )
    assert metadata["profile_mode"] == "full" and "third" in text
    assert "SOURCE TEXT SENTINEL" in text
    profile["room_traits_json"][0]["descriptions"][2] = "long " * 3000
    text, metadata = protocol.render(
        Tokenizer(), source(), "reddit", "target_lm_trait", False, profile
    )
    assert metadata["profile_mode"] == "titles_all_keywords_first_two_descriptions"
    assert "first" in text and "second" in text and "long" not in text
    assert "Reddit audience behavior profile:" not in text
    profile["room_traits_json"][0]["descriptions"][0] = "long " * 3000
    with pytest.raises(ValueError):
        protocol.render(Tokenizer(), source(), "reddit", "target_lm_trait", False, profile)


def test_prepared_manifest_passes_loreft_prompt_validation(tmp_path):
    import json

    from transfer_eval.methods.loreft.train import load_records

    manifest = protocol.training_manifest()
    assert manifest["selection"]["source"] == "val"
    for variant in protocol.VARIANTS:
        prompt, _ = protocol.render(
            Tokenizer(),
            source(),
            "reddit",
            variant,
            variant == "target_lm_paired",
            {"room_traits_json": []},
        )
        for split in ["train", "val"]:
            path = tmp_path / f"{variant}.{split}.jsonl"
            path.write_text(
                json.dumps(
                    dict(
                        post_id="target",
                        platform="reddit",
                        split=split,
                        prompt=prompt,
                        completion="Text",
                    )
                )
                + "\n"
            )
            assert len(load_records(path, split, manifest["prompt_template"])) == 1


def test_annotation_variants_take_source_text_in_training_only_when_requested():
    include = protocol.training_includes_source_text
    assert not include("target_lm") and not include("target_lm", True)
    assert include("target_lm_paired") and include("target_lm_paired", True)
    for variant in ("target_lm_aspect", "target_lm_trait"):
        assert not include(variant)
        assert include(variant, True)


def test_aspect_prompt_with_source_text_keeps_every_aspect_and_the_text():
    text, metadata = protocol.render(
        Tokenizer(), source(), "reddit", "target_lm_aspect", True, None
    )
    assert all(f"aspect-{i}" in text for i in range(9))
    assert "SOURCE TEXT SENTINEL" in text
    assert text.index("Source aspects:") < text.index("LinkedIn source text:")
    assert metadata["source_post_in_prompt"] is True


def _grid():
    import sys

    scripts = Path(__file__).resolve().parents[1] / "scripts/v4_subset"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("method_grid_test", scripts / "method_grid.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def _fake_run(root, variant_text):
    import json

    (root / "prepared/training").mkdir(parents=True)
    (root / "evaluation").mkdir()
    (root / "prepared/inference.json").write_text("{}")
    for variant in ("target_lm", "target_lm_aspect"):
        for part in ("train", "dev"):
            (root / f"prepared/training/{variant}.{part}.jsonl").write_text(variant_text[variant])
        for style in ("with_source", "without_source"):
            name = f"lora_{variant}_{style}"
            (root / f"evaluation/outputs.{name}.test.jsonl").write_text(json.dumps({"x": name}))
            (root / f"evaluation/transfer_fn.{name}.json").write_text("{}")


def test_reuse_copies_unchanged_jobs_and_refuses_changed_inputs(tmp_path):
    grid = _grid()
    old, new = tmp_path / "old", tmp_path / "new"
    _fake_run(old, {"target_lm": "base", "target_lm_aspect": "annotations only"})
    _fake_run(new, {"target_lm": "base", "target_lm_aspect": "annotations plus source"})
    for f in (new / "evaluation").iterdir():
        f.unlink()
    grid.reuse_outputs(new, old, [("lora", "target_lm")])
    assert (new / "evaluation/outputs.lora_target_lm_with_source.test.jsonl").exists()
    with pytest.raises(RuntimeError, match="inputs differ"):
        grid.reuse_outputs(new, old, [("lora", "target_lm_aspect")])
