"""Regression checks for the V3 study's measurement-critical changes."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from transfer_eval.data.build_training import TARGET_LM_PROMPT, render_prompt
from transfer_eval.data.schema import TransferTask
from transfer_eval.methods.loreft.model import LoreftConfig, LoreftModel
from transfer_eval.methods.loreft.train import batch_loss, encode, load_records
from transfer_eval.transfer.conditioning import InferenceConditioner

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/v3_subset/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_completion_only_logits_preserve_loss_and_adapter_gradients():
    torch.manual_seed(4)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    for p in base.parameters():
        p.requires_grad_(False)
    model = LoreftModel(base, LoreftConfig(layers=(0,), rank=2))
    example = dict(input_ids=[1, 2, 3, 4, 5, 6], labels=[-100] * 3 + [4, 5, 6], n_prompt=3)
    full, n = batch_loss(model, example, "cpu")
    full.backward()
    gradients = [p.grad.clone() for p in model.interventions.parameters()]
    model.zero_grad(set_to_none=True)
    compact, m = batch_loss(model, dict(example, completion_logits_only=True), "cpu")
    compact.backward()
    assert n == m == 3
    torch.testing.assert_close(full, compact)
    for expected, p in zip(gradients, model.interventions.parameters(), strict=True):
        torch.testing.assert_close(expected, p.grad)


def test_full_traits_are_verbatim_and_selected_by_target_platform(tmp_path):
    path = tmp_path / "profiles.json"
    full = json.dumps(
        {
            "summary": "FULL SUMMARY",
            "traits": [{"title": "T", "descriptions": ["one", "two", "three"]}],
        }
    )
    path.write_text(
        json.dumps({"profiles": {"room::reddit": full, "room::twitter": "TWITTER PROFILE"}})
    )
    task = TransferTask(
        task_id="t",
        cell_id="c",
        room="room",
        topic="topic",
        domain="domain",
        split="heldout",
        source_platform="linkedin",
        target_platform="reddit",
        source_post_id="p",
        source_text="source",
    )
    conditioner = InferenceConditioner(mode="trait_source", trait_profile_file=path)
    assert full in conditioner.render(task)
    assert "TWITTER PROFILE" not in conditioner.render(task)
    assert "TWITTER PROFILE" in conditioner.render(
        task.model_copy(update={"target_platform": "twitter"})
    )
    with pytest.raises(LookupError):
        conditioner.render(task.model_copy(update={"target_platform": "quora"}))


def test_short_profile_keeps_all_keywords_and_first_two_descriptions():
    module = load_script("build")
    profile = {
        "summary": "omit",
        "traits": [
            {
                "title": "T",
                "keywordTags": ["a", "b", "c"],
                "descriptions": ["first", "second", "third"],
                "decisionBiases": ["omit bias"],
            }
        ],
    }
    short = module.trait_text(profile, True)
    assert short == "T\nKeywords: a; b; c\nfirst\nsecond"
    assert json.loads(module.trait_text(profile, False)) == profile


def test_preserve_prompt_fails_instead_of_silently_truncating():
    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            return "wrapped"

        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(100 if text == "wrapped" else 10))}

    with pytest.raises(ValueError, match="Full prompt exceeds budget"):
        encode(
            Tokenizer(),
            {"post_id": "p", "prompt": "x", "completion": "y"},
            128,
            64,
            preserve_prompt=True,
        )


def test_training_loader_accepts_platform_specific_mixed_targets(tmp_path):
    rows = []
    for platform in ("linkedin", "reddit", "quora", "twitter"):
        rows.append(
            dict(
                post_id=platform,
                platform=platform,
                split="train",
                prompt=render_prompt(room="r", topic="t", domain="d", target_platform=platform),
                completion="post",
            )
        )
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(load_records(path, "train", TARGET_LM_PROMPT)) == 4


def test_plot_uses_joint_common_finite_cells_on_both_axes():
    plot = load_script("plot")
    report = {"per_cell": {}}
    for name in plot.NAMES:
        report["per_cell"][f"{name}.semantic"] = {
            "a": {"source_similarity": 0.5},
            "b": {"source_similarity": 0.9},
        }
        report["per_cell"][f"{name}.trm"] = {"a": {"trm": 0.1}, "b": {"trm": 0.7}}
    report["per_cell"]["loreft_target_lm.trm"]["b"]["trm"] = float("nan")
    for p in plot.points(report).values():
        assert p["n_cells"] == 1
        np.testing.assert_allclose(p["mean"], [0.5, 0.1])


def test_style_projection_handles_quora_twitter_without_reddit():
    from transfer_eval.features.embeddings import style_directions

    vectors = np.random.default_rng(9).normal(size=(20, 8))
    original = style_directions(vectors, ["linkedin"] * 10 + ["reddit"] * 10)
    new = style_directions(vectors, ["quora"] * 10 + ["twitter"] * 10)
    np.testing.assert_allclose(original @ original.T, new @ new.T, atol=1e-10)


def test_plot_renders_both_arms_and_all_directions(tmp_path, monkeypatch):
    plot = load_script("plot")
    monkeypatch.setattr(plot, "RUN", tmp_path)
    platforms = ("linkedin", "reddit", "quora", "twitter")
    for arm in ("linkedin_reddit", "four_platform"):
        directions = (
            [("linkedin", "reddit")]
            if arm == "linkedin_reddit"
            else [(s, t) for s in platforms for t in platforms if s != t]
        )
        for source, target in directions:
            report = {
                "embedding_space": {"model": "google/embeddinggemma-300m", "dim": 256},
                "per_cell": {},
            }
            for index, name in enumerate(plot.NAMES):
                report["per_cell"][f"{name}.semantic"] = {
                    f"c{i}": {"source_similarity": 0.2 + index * 0.09 + i * 0.001}
                    for i in range(12)
                }
                report["per_cell"][f"{name}.trm"] = {
                    f"c{i}": {"trm": 0.1 + index * 0.025 + i * 0.001} for i in range(12)
                }
            directory = tmp_path / arm / f"{source}_to_{target}"
            directory.mkdir(parents=True)
            (directory / "report.heldout.embeddinggemma-300m-d256.json").write_text(
                json.dumps(report)
            )
    plot.main()
    assert len(list(tmp_path.glob("*.png"))) == 2
    assert len(list(tmp_path.glob("*.pdf"))) == 2
    assert len(json.loads((tmp_path / "four_platform-plot-data.json").read_text())) == 12
