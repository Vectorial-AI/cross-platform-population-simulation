"""CPU tests for Residual Prompt Tuning, DePT, and ADePT."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from transfer_eval.methods.advanced_prompt.model import (  # noqa: E402
    AdvancedPromptConfig,
    AdvancedPromptModel,
    PromptAdapter,
)


def _config(method: str, **updates) -> AdvancedPromptConfig:
    values = {
        "method": method,
        "hidden_size": 4,
        "n_virtual_tokens": 2,
        "rank": 2,
        "max_positions": 6,
        "offset_alpha": 2**0.5,
        "residual_bottleneck": 2,
    }
    values.update(updates)
    return AdvancedPromptConfig(**values)


def test_residual_prompt_starts_as_plain_prompt_and_collapses_for_inference(tmp_path):
    adapter = PromptAdapter(_config("residual_prompt"))
    assert torch.equal(adapter.effective_prompt(), adapter.prompt)
    with torch.no_grad():
        adapter.residual_up.weight.fill_(0.25)
        adapter.residual_up.bias.fill_(0.1)
    projected = adapter.effective_prompt().detach().clone()
    adapter.save_adapter(tmp_path)

    state = torch.load(tmp_path / "adapter.pt", weights_only=True)
    assert set(state) == {"prompt"}
    restored = PromptAdapter(_config("residual_prompt"))
    restored.load_adapter(tmp_path)
    assert torch.allclose(restored.effective_prompt(), projected)


def test_dept_uses_positions_over_real_tokens_not_left_padding():
    adapter = PromptAdapter(_config("dept_prompt"))
    with torch.no_grad():
        adapter.position_a.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        )
        adapter.position_b.copy_(
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        )
    embeddings = torch.zeros(2, 4, 4)
    attention = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    adapted = adapter.adapt_embeddings(embeddings, attention, attention.bool())
    assert torch.equal(adapted[0, 0], torch.zeros(4))
    assert torch.equal(adapted[0, 2], adapted[1, 0])
    assert torch.equal(adapted[0, 3], adapted[1, 1])


def test_embedding_offsets_touch_context_but_not_completion_tokens():
    adapter = PromptAdapter(_config("adept_prompt"))
    with torch.no_grad():
        adapter.token_down.weight.fill_(1.0)
        adapter.token_down.bias.zero_()
        adapter.token_up.weight.fill_(1.0)
        adapter.token_up.bias.zero_()
    embeddings = torch.ones(1, 3, 4)
    attention = torch.ones(1, 3, dtype=torch.long)
    labels = torch.tensor([[-100, 7, 8]])
    adapted, _, full_labels = adapter.prepare_inputs(embeddings, attention, labels)
    # Two virtual tokens precede the three real tokens.
    assert not torch.equal(adapted[0, 2], embeddings[0, 0])
    assert torch.equal(adapted[0, 3], embeddings[0, 1])
    assert torch.equal(adapted[0, 4], embeddings[0, 2])
    assert full_labels.tolist() == [[-100, -100, -100, 7, 8]]


def test_dept_refuses_untrained_positions():
    adapter = PromptAdapter(_config("dept_prompt", max_positions=2))
    embeddings = torch.zeros(1, 3, 4)
    attention = torch.ones(1, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="max_positions"):
        adapter.adapt_embeddings(embeddings, attention, attention.bool())


class _FakeBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(20, 4)
        self.config = SimpleNamespace(hidden_size=4)
        self.forward_call = None
        self.generate_call = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, **kwargs):
        self.forward_call = kwargs
        return SimpleNamespace(loss=kwargs["inputs_embeds"].sum())

    def generate(self, **kwargs):
        self.generate_call = kwargs
        return kwargs["input_ids"]


def test_wrapper_freezes_base_and_extends_forward_and_generation_inputs():
    base = _FakeBase()
    model = AdvancedPromptModel(base, PromptAdapter(_config("residual_prompt")))
    assert not any(parameter.requires_grad for parameter in base.parameters())
    ids = torch.tensor([[3, 4, 5]])
    attention = torch.ones_like(ids)
    labels = torch.tensor([[-100, 4, 5]])
    model(ids, attention, labels)
    assert base.forward_call["inputs_embeds"].shape == (1, 5, 4)
    assert base.forward_call["attention_mask"].shape == (1, 5)
    assert base.forward_call["labels"].tolist() == [[-100, -100, -100, 4, 5]]

    generated = model.generate(ids, attention)
    assert generated.shape == (1, 5)
    assert base.generate_call["inputs_embeds"].shape == (1, 5, 4)
    assert base.generate_call["input_ids"].tolist() == [[0, 0, 3, 4, 5]]


def _artifact(tmp_path, method):
    directory = tmp_path / method
    directory.mkdir()
    cfg = _config(method)
    (directory / "adapter.pt").write_bytes(b"placeholder")
    (directory / "adapter_config.json").write_text(
        json.dumps(cfg.__dict__), encoding="utf-8"
    )
    (directory / "training_config.json").write_text(
        json.dumps({"method": method, "variant": "target_lm_paired"}), encoding="utf-8"
    )
    return directory


@pytest.mark.parametrize("method", ["residual_prompt", "dept_prompt", "adept_prompt"])
def test_each_transfer_name_is_registered_and_checks_artifact_method(tmp_path, method):
    from transfer_eval.transfer.base import build_transfer_fn

    transfer = build_transfer_fn(method, adapter_dir=_artifact(tmp_path, method))
    assert transfer.expected_method == method
    assert transfer.variant == "target_lm_paired"


def test_transfer_rejects_an_artifact_for_a_different_method(tmp_path):
    from transfer_eval.transfer.advanced_prompt import DePTTransfer

    with pytest.raises(ValueError, match="not 'dept_prompt'"):
        DePTTransfer(adapter_dir=_artifact(tmp_path, "adept_prompt"))
