"""CPU tests for the Angular Steering geometry and harness contract."""

from __future__ import annotations

import pytest

from transfer_eval.data.schema import TransferTask
from transfer_eval.methods.angular_steering.fit import build_plane
from transfer_eval.methods.angular_steering.runtime import (
    ARTIFACT_FORMAT,
    AngularSpec,
    angular_transform,
    apply_angular_steering,
    load_artifact,
    normalized_basis,
)
from transfer_eval.methods.angular_steering.sweep import select_pareto_point
from transfer_eval.transfer.base import Corpus, build_transfer_fn

torch = pytest.importorskip("torch")

HIDDEN = 4
LAYERS = 2


def _artifact(tmp_path):
    artifact = {
        "format": ARTIFACT_FORMAT,
        "method": "angular_steering",
        "paper": "https://arxiv.org/abs/2510.26243",
        "base_model": "test/model",
        "initial_adapter": None,
        "variant": "target_lm",
        "hidden_size": HIDDEN,
        "source_platform": "linkedin",
        "target_platform": "reddit",
        "direction_orientation": "source minus target",
        "sites": [
            {"layer": layer, "kind": kind}
            for layer in range(1, LAYERS + 1)
            for kind in ("pre_attention", "pre_mlp")
        ],
        "basis": {
            "b1": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "b2": torch.tensor([0.0, 1.0, 0.0, 0.0]),
        },
        "selected_candidate": {
            "index": 0,
            "layer": 1,
            "kind": "pre_attention",
            "mean_cosine": 0.9,
        },
        "counts": {"n_source_pooled": 10, "n_target_pooled": 11},
        "fit_config": {},
    }
    path = tmp_path / "angular_steering.target_lm.pt"
    torch.save(artifact, path)
    return path


def _task(task_id="t1"):
    return TransferTask(
        task_id=task_id,
        cell_id="c1",
        room="cto",
        topic="ai",
        domain="Software Engineering",
        split="val",
        source_platform="linkedin",
        target_platform="reddit",
        source_post_id="p1",
        source_text="a source post",
        target_reference_ids=[],
        exemplar_ids=[],
        heldout_cell=False,
    )


def test_gram_schmidt_returns_an_orthonormal_basis():
    b1, b2 = normalized_basis(
        torch.tensor([2.0, 0.0, 0.0]),
        torch.tensor([1.0, 3.0, 0.0]),
    )
    assert float(b1.norm()) == pytest.approx(1.0)
    assert float(b2.norm()) == pytest.approx(1.0)
    assert float(torch.dot(b1, b2)) == pytest.approx(0.0, abs=1e-7)


def test_degenerate_plane_is_rejected():
    with pytest.raises(ValueError, match="2D steering plane"):
        normalized_basis(torch.tensor([1.0, 0.0]), torch.tensor([2.0, 0.0]))


def test_rotation_preserves_norm_and_the_orthogonal_component():
    hidden = torch.tensor([[[3.0, 4.0, 7.0, -2.0]]])
    b1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    rotated = angular_transform(hidden, b1, b2, angle_degrees=90, adaptive=False)
    assert rotated[0, 0].tolist() == pytest.approx([0.0, 5.0, 7.0, -2.0], abs=1e-6)
    assert float(rotated.norm()) == pytest.approx(float(hidden.norm()))


def test_adaptive_rotation_changes_only_source_aligned_tokens():
    hidden = torch.tensor([[[2.0, 0.0, 5.0, 0.0], [-2.0, 0.0, 5.0, 0.0]]])
    b1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    rotated = angular_transform(hidden, b1, b2, angle_degrees=180, adaptive=True)
    assert rotated[0, 0].tolist() == pytest.approx([-2.0, 0.0, 5.0, 0.0], abs=1e-6)
    assert rotated[0, 1].tolist() == hidden[0, 1].tolist()


def test_plane_fit_produces_a_fixed_orthonormal_basis():
    candidates = torch.tensor(
        [
            [1.0, 0.1, 0.0, 0.0],
            [1.0, 0.2, 0.0, 0.0],
            [1.0, -0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],  # omitted final-site spike
        ]
    )
    plane = build_plane(candidates, omit_last=True)
    assert 0 <= plane["selected_candidate"] < 3
    assert float(plane["b1"].norm()) == pytest.approx(1.0)
    assert float(plane["b2"].norm()) == pytest.approx(1.0)
    assert float(torch.dot(plane["b1"], plane["b2"])) == pytest.approx(0.0, abs=1e-6)
    assert plane["omitted_last_candidate"] is True


def test_sweep_selects_only_non_inferior_non_degenerate_points():
    results = [
        {"baseline": True, "centroid_cos": 0.7, "source_cos": 0.8, "degeneracy": 0.0},
        {"baseline": False, "angle_degrees": 120, "centroid_cos": 0.8,
         "source_cos": 0.81, "degeneracy": 0.0},
        {"baseline": False, "angle_degrees": 180, "centroid_cos": 0.9,
         "source_cos": 0.79, "degeneracy": 0.0},
        {"baseline": False, "angle_degrees": 240, "centroid_cos": 0.9,
         "source_cos": 0.9, "degeneracy": 0.2},
    ]
    chosen, baseline, eligible = select_pareto_point(results, max_degeneracy=0.15)
    assert baseline is results[0]
    assert eligible == [results[1]]
    assert chosen is results[1]


def test_load_artifact_rejects_plain_additive_steering(tmp_path):
    path = tmp_path / "wrong.pt"
    torch.save({"format": 1, "method": "steering"}, path)
    with pytest.raises(ValueError, match="not an Angular"):
        load_artifact(path)


def test_hooks_rotate_both_norm_sites_and_are_removed(tmp_path):
    class Norm(torch.nn.Module):
        def forward(self, value):
            return value

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = Norm()
            self.post_attention_layernorm = Norm()

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block() for _ in range(LAYERS)])

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Decoder()

    model = Model()
    artifact = load_artifact(_artifact(tmp_path))
    value = torch.tensor([[[2.0, 0.0, 3.0, 0.0]]])
    spec = AngularSpec(angle_degrees=180, adaptive=False)
    with apply_angular_steering(model, artifact, spec):
        for block in model.model.layers:
            assert block.input_layernorm(value)[0, 0].tolist() == pytest.approx(
                [-2.0, 0.0, 3.0, 0.0], abs=1e-6
            )
            assert block.post_attention_layernorm(value)[0, 0].tolist() == pytest.approx(
                [-2.0, 0.0, 3.0, 0.0], abs=1e-6
            )
    assert model.model.layers[0].input_layernorm(value).tolist() == value.tolist()


def test_missing_artifact_records_one_failure_per_task_and_draw(tmp_path):
    fn = build_transfer_fn(
        "angular_steering",
        artifact=str(tmp_path / "absent.pt"),
        n_samples=3,
    )
    outputs = fn.run([_task("t1"), _task("t2")], Corpus([]))
    assert len(outputs) == 6
    assert [output.meta["sample_index"] for output in outputs] == [0, 1, 2, 0, 1, 2]
    assert all(output.output_text == "" and output.meta["ok"] is False for output in outputs)


def test_description_records_geometry_and_selection(tmp_path):
    path = _artifact(tmp_path)
    (tmp_path / "chosen.angular_steering.target_lm.json").write_text(
        '{"angle_degrees": 170, "adaptive": false}', encoding="utf-8"
    )
    fn = build_transfer_fn("angular_steering", artifact=str(path))
    description = fn.describe()
    assert description["angle_degrees"] == 170.0
    assert description["adaptive"] is False
    assert len(description["intervention_sites"]) == 2 * LAYERS
    assert description["counts"]["n_source_pooled"] == 10
    assert description["artifact_sha256"]


def test_raising_generator_still_records_every_output(tmp_path):
    fn = build_transfer_fn(
        "angular_steering", artifact=str(_artifact(tmp_path)), n_samples=2
    )
    assert fn._ensure_artifact()  # noqa: SLF001

    class Exploding:
        def generate(self, items, spec, draw=0):
            raise RuntimeError("gpu fell over")

    fn._gen = Exploding()  # noqa: SLF001
    fn._ensure_loaded = lambda: True  # noqa: SLF001
    outputs = fn.run([_task("t1"), _task("t2")], Corpus([]))
    assert len(outputs) == 4
    assert all(output.meta["ok"] is False for output in outputs)
    assert all("gpu fell over" in output.meta["error"] for output in outputs)
