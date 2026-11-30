"""CPU tests for the LoReFT equation and position selection."""

from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from transfer_eval.data.schema import TransferTask
from transfer_eval.methods.loreft.model import (
    LoreftConfig,
    LoreftIntervention,
    LoreftModel,
    prompt_positions,
)
from transfer_eval.transfer.conditioning import InferenceConditioner
from transfer_eval.transfer.loreft import LoreftTransfer


def test_prompt_positions_are_disjoint_and_stay_inside_prompt():
    assert prompt_positions(10, 2, 3) == [0, 1, 7, 8, 9]
    assert prompt_positions(3, 4, 4) == [0, 1, 2]
    assert prompt_positions(0, 1, 1) == []


def test_source_free_prompt_matches_target_lm_training_context():
    transfer = LoreftTransfer.__new__(LoreftTransfer)
    transfer.conditioner = InferenceConditioner(mode="source_free")
    transfer.source_free = True
    task = TransferTask(
        task_id="task-1",
        cell_id="cell-1",
        room="software_engineers",
        topic="career_growth",
        domain="work",
        split="heldout",
        source_platform="linkedin",
        target_platform="reddit",
        source_post_id="source-1",
        source_text="THIS SOURCE POST MUST NOT APPEAR",
    )

    prompt = transfer._prompt(task)

    assert "THIS SOURCE POST MUST NOT APPEAR" not in prompt
    assert "content to carry across" not in prompt
    assert prompt == (
        "Audience: software engineers\n"
        "Domain: work\n"
        "Topic: career growth\n"
        "Platform: Reddit\n"
        "Write a Reddit post from this audience about this topic.\n"
    )


def test_zero_affine_map_projects_out_the_learned_subspace():
    intervention = LoreftIntervention(8, 2, dtype=torch.float32)
    with torch.no_grad():
        intervention.learned_source.weight.zero_()
        intervention.learned_source.bias.zero_()
    hidden = torch.randn(5, 8)
    result = intervention(hidden)
    coordinates = torch.nn.functional.linear(result, intervention.rotate.weight.T)
    assert torch.allclose(coordinates, torch.zeros_like(coordinates), atol=1e-5)


def test_only_intervention_parameters_are_trainable():
    intervention = LoreftIntervention(8, 2, dtype=torch.float32)
    loss = intervention(torch.randn(3, 8)).square().sum()
    loss.backward()
    assert all(parameter.grad is not None for parameter in intervention.parameters())


def test_bfloat16_intervention_initializes_on_cpu():
    intervention = LoreftIntervention(8, 2, dtype=torch.bfloat16, device="cpu")
    assert intervention.rotate.weight.dtype == torch.float32
    assert intervention.learned_source.weight.dtype == torch.bfloat16
    result = intervention(torch.randn(3, 8, dtype=torch.bfloat16))
    assert result.dtype == torch.bfloat16


def test_rotation_is_orthogonal_without_a_full_width_backing_buffer():
    intervention = LoreftIntervention(128, 4, dtype=torch.bfloat16, device="cpu")
    rotation = intervention.rotate.weight.detach()
    assert torch.allclose(rotation.T @ rotation, torch.eye(4), atol=1e-5)
    # A thin rank-4 intervention should not serialize a hidden 128x128 basis.
    assert sum(value.numel() for value in intervention.state_dict().values()) < 2_000


def test_intervention_context_survives_checkpoint_recomputation():
    class ToyBase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1, hidden_size=8)
            self.model = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Linear(8, 8)]))
            self.projection = torch.nn.Linear(8, 4)

        @property
        def device(self):
            return next(self.parameters()).device

        def forward(self, input_vectors):
            hidden = checkpoint(self.model.layers[0], input_vectors, use_reentrant=False)
            return SimpleNamespace(logits=self.projection(hidden))

    wrapped = LoreftModel(
        ToyBase(), LoreftConfig(layers=(0,), rank=2, first_n=1, last_n=1)
    )
    inputs = torch.randn(1, 4, 8, requires_grad=True)
    loss = wrapped(input_vectors=inputs, intervention_prompt_lengths=[4]).logits.sum()
    loss.backward()
    wrapped.clear_intervention_context()
    assert all(parameter.grad is not None for parameter in wrapped.interventions.parameters())
