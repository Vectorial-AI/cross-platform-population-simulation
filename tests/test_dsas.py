"""CPU tests for Dynamically Scaled Activation Steering."""

from __future__ import annotations

import pytest

from transfer_eval.data.schema import TransferTask
from transfer_eval.methods.dsas.runtime import (
    ARTIFACT_FORMAT,
    apply_dynamic_steering,
    dynamic_scale,
    load_artifact,
)
from transfer_eval.methods.dsas.train import ActivationState, build_artifact, fit_gate
from transfer_eval.transfer import dsas as _dsas  # noqa: F401
from transfer_eval.transfer.base import Corpus, available, build_transfer_fn

torch = pytest.importorskip("torch")

HIDDEN = 6
N_HIDDEN_STATES = 4


def _artifact(tmp_path, *, enabled=True, variant="target_lm"):
    vector = torch.zeros(N_HIDDEN_STATES, HIDDEN)
    vector[:, 0] = 1.0
    gates = {
        layer: {
            "theta": torch.tensor([1.0, 0, 0, 0, 0, 0]),
            "center": torch.zeros(HIDDEN),
            "bias": 0.0,
            "cv_accuracy": 0.9,
            "enabled": enabled,
            "pca_dim": 5,
        }
        for layer in range(1, N_HIDDEN_STATES)
    }
    artifact = {
        "format": ARTIFACT_FORMAT,
        "method": "dsas",
        "paper": "https://arxiv.org/abs/2512.03661",
        "base_model": "test/model",
        "initial_adapter": None,
        "variant": variant,
        "hidden_size": HIDDEN,
        "layers": list(gates),
        "gates": gates,
        "global": {"vector": vector, "n_target": 20, "n_source": 21},
        "per_cell": {},
        "per_audience": {},
        "act_norm": torch.full((N_HIDDEN_STATES,), 2.0),
        "counts": {},
        "source_platform": "linkedin",
        "control_platform": "reddit",
        "steering_artifact": {"path": "steering.pt", "sha256": "abc"},
        "fit_config": {"pca_dim": 5, "accuracy_threshold": 0.75},
    }
    path = tmp_path / f"dsas.{variant}.pt"
    torch.save(artifact, path)
    return path


def _task(task_id="t1"):
    return TransferTask(
        task_id=task_id,
        cell_id="backend_engineer::ai",
        room="backend_engineer",
        topic="ai",
        domain="Software Engineering",
        split="val",
        source_platform="linkedin",
        target_platform="reddit",
        source_post_id="source-1",
        source_text="a LinkedIn source post",
        target_reference_ids=[],
        exemplar_ids=[],
        heldout_cell=False,
    )


def test_dsas_is_registered():
    assert "dsas" in available()


def test_load_artifact_rejects_plain_steering_artifact(tmp_path):
    path = tmp_path / "plain.pt"
    torch.save({"format": 1, "method": "steering"}, path)
    with pytest.raises(ValueError, match="not a dsas artifact"):
        load_artifact(path)


def test_dynamic_scale_is_a_per_token_sigmoid():
    hidden = torch.tensor([[[-2.0] + [0.0] * 5, [0.0] * 6, [2.0] + [0.0] * 5]])
    gate = {"theta": torch.tensor([1.0, 0, 0, 0, 0, 0]), "center": torch.zeros(6), "bias": 0.0}
    scales = dynamic_scale(hidden, gate)
    assert tuple(scales.shape) == (1, 3)
    assert scales[0].tolist() == pytest.approx([0.1192, 0.5, 0.8808], abs=1e-4)


def test_hook_interpolates_the_steering_delta_and_removes_itself(tmp_path):
    class Block(torch.nn.Module):
        def forward(self, value):
            return value

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block() for _ in range(3)])

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Decoder()

    model = Model()
    artifact = load_artifact(_artifact(tmp_path))
    delta = torch.zeros(HIDDEN)
    delta[0] = 2.0
    value = torch.zeros(1, 2, HIDDEN)
    with apply_dynamic_steering(model, {1: delta}, artifact):
        shifted = model.model.layers[0](value)
    after = model.model.layers[0](value)
    # sigmoid(0) = 0.5, so equation 3.4 adds half of the CAA delta.
    assert shifted[0, :, 0].tolist() == pytest.approx([1.0, 1.0])
    assert float(after.abs().sum()) == 0.0


def test_only_disabled_requested_layers_fail_instead_of_silently_not_steering(tmp_path):
    class Block(torch.nn.Module):
        def forward(self, value):
            return value

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = type("Decoder", (), {})()
            self.model.layers = torch.nn.ModuleList([Block() for _ in range(3)])

    model = Model()
    artifact = load_artifact(_artifact(tmp_path, enabled=False))
    value = torch.zeros(1, 1, HIDDEN)
    with pytest.raises(ValueError, match="none of the requested DSAS layers"):
        with apply_dynamic_steering(model, {1: torch.ones(HIDDEN)}, artifact):
            model.model.layers[0](value)


def test_fit_gate_recovers_a_separable_source_direction():
    generator = torch.Generator().manual_seed(7)
    control = torch.randn(30, HIDDEN, generator=generator) * 0.1 - 1.0
    source = torch.randn(30, HIDDEN, generator=generator) * 0.1 + 1.0
    matrix = torch.cat((control, source)).numpy()
    labels = [0] * len(control) + [1] * len(source)
    gate = fit_gate(matrix, labels, pca_dim=5, cv_folds=5, seed=17, max_iter=500)
    assert tuple(gate["theta"].shape) == (HIDDEN,)
    assert tuple(gate["center"].shape) == (HIDDEN,)
    assert gate["cv_accuracy"] > 0.95
    assert gate["source_strength_mean"] > gate["control_strength_mean"]


def test_full_fit_rejects_a_different_pool_than_the_steering_vector():
    state = ActivationState()
    state.activations = [torch.zeros(N_HIDDEN_STATES, HIDDEN) for _ in range(4)]
    state.labels = [0, 0, 1, 1]
    state.post_ids = ["c1", "c2", "s1", "s2"]
    steering = {
        "global": {
            "vector": torch.zeros(N_HIDDEN_STATES, HIDDEN),
            "n_target": 3,
            "n_source": 2,
        }
    }
    args = type("Args", (), {"limit": 0})()
    with pytest.raises(RuntimeError, match="same pooled posts"):
        build_artifact(state, steering, args, {})


def test_missing_artifact_records_every_task_and_draw(tmp_path):
    fn = build_transfer_fn("dsas", artifact=tmp_path / "missing.pt", n_samples=3)
    outputs = fn.run([_task("one"), _task("two")], Corpus([]))
    assert len(outputs) == 6
    assert all(output.meta["ok"] is False for output in outputs)
    assert all(output.output_text == "" for output in outputs)
    assert [output.meta["sample_index"] for output in outputs] == [0, 1, 2, 0, 1, 2]


def test_environment_selects_dsas_artifact(monkeypatch, tmp_path):
    path = _artifact(tmp_path, variant="target_lm_paired")
    monkeypatch.setenv("HARNESS_DSAS_ARTIFACT", str(path))
    monkeypatch.setenv("HARNESS_DSAS_VARIANT", "target_lm_paired")
    monkeypatch.setenv("HARNESS_DSAS_LAYERS", "1,3")
    monkeypatch.setenv("HARNESS_DSAS_ALPHA", "0.5")
    fn = build_transfer_fn("dsas")
    assert fn.artifact_path == path
    assert fn.variant == "target_lm_paired"
    assert fn.layers == (1, 3)
    assert fn.alpha == pytest.approx(0.5)


def test_describe_records_gate_and_source_artifact(tmp_path):
    fn = build_transfer_fn("dsas", artifact=_artifact(tmp_path), layer=1, alpha=0.5)
    description = fn.describe()
    assert description["method"] == "CAA + Dynamically Scaled Activation Steering"
    assert description["dynamic_gate"]["source_class"] == "linkedin"
    assert description["dynamic_gate"]["requested_layer_enabled"] == {"1": True}
    assert description["source_steering_artifact"]["sha256"] == "abc"
