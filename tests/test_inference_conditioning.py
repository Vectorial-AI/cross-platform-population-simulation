"""Prompt-condition grid and train-only aspect-profile provenance."""

import json

import pytest

from transfer_eval.data.schema import TransferTask
from transfer_eval.transfer.conditioning import InferenceConditioner


def _task(cell_id: str = "room::topic") -> TransferTask:
    return TransferTask(
        task_id="task-1",
        cell_id=cell_id,
        room="room",
        topic="topic",
        domain="domain",
        split="heldout",
        source_platform="linkedin",
        target_platform="reddit",
        source_post_id="source-1",
        source_text="SOURCE TEXT",
    )


def _profiles(tmp_path, split: str = "train"):
    path = tmp_path / "aspects.jsonl"
    path.write_text(
        json.dumps(
            {
                "post_id": "target-train-1",
                "cell_id": "room::topic",
                "split": split,
                "aspects": [{"name": "quality", "score": 1.0}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_aspect_only_reproduces_training_block_without_source(tmp_path):
    conditioner = InferenceConditioner(
        mode="aspect", aspect_profile_file=_profiles(tmp_path)
    )
    prompt = conditioner.render(_task())
    assert "--- emphasise these aspects ---\n- quality (1.0)\n--- end aspects ---" in prompt
    assert "SOURCE TEXT" not in prompt
    assert "content to carry across" not in prompt


def test_aspect_source_contains_both_blocks(tmp_path):
    conditioner = InferenceConditioner(
        mode="aspect_source", aspect_profile_file=_profiles(tmp_path)
    )
    prompt = conditioner.render(_task())
    assert "- quality (1.0)" in prompt
    assert "SOURCE TEXT" in prompt
    assert prompt.index("end aspects") < prompt.index("content to carry across")


def test_missing_same_cell_profile_is_not_silently_substituted(tmp_path):
    conditioner = InferenceConditioner(
        mode="aspect", aspect_profile_file=_profiles(tmp_path)
    )
    with pytest.raises(LookupError, match="no train-split aspect profile"):
        conditioner.render(_task("other::cell"))


def test_non_train_aspect_profile_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-train record"):
        InferenceConditioner(
            mode="aspect", aspect_profile_file=_profiles(tmp_path, split="test")
        )


def test_trait_source_contains_trait_and_source_blocks(tmp_path):
    path = tmp_path / "traits.json"
    path.write_text(
        json.dumps(
            {
                "profiles": {
                    "room": [
                        {"title": "Decision drivers", "keywords": ["evidence first"]}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    conditioner = InferenceConditioner(mode="trait_source", trait_profile_file=path)
    prompt = conditioner.render(_task())
    assert "Decision drivers:\n- evidence first" in prompt
    assert "SOURCE TEXT" in prompt


def test_missing_trait_profile_is_not_silently_omitted(tmp_path):
    path = tmp_path / "traits.json"
    path.write_text(
        json.dumps({"profiles": {"another_room": [{"title": "x", "keywords": ["y"]}]}}),
        encoding="utf-8",
    )
    conditioner = InferenceConditioner(mode="trait_source", trait_profile_file=path)
    with pytest.raises(LookupError, match="no target-platform trait profile"):
        conditioner.render(_task())
