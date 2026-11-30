"""Artifact and hook machinery for Angular Steering.

The implementation follows equations 2 and 3 of *Angular Steering: Behavior
Control via Rotation in Activation Space*.  The two axes are stored as vectors,
not as a dense ``hidden_size x hidden_size`` projection matrix: projecting onto
an orthonormal two-vector basis is both mathematically identical and linear in
the model width.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..steering.runtime import decoder_layers, file_sha256

ARTIFACT_FORMAT = 1
PAPER_URL = "https://arxiv.org/abs/2510.26243"


@dataclass
class AngularSpec:
    """A resolved Angular Steering intervention."""

    angle_degrees: float
    adaptive: bool = True
    source: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "angle_degrees": self.angle_degrees,
            "adaptive": self.adaptive,
            **self.source,
        }


def load_artifact(path: str | Path, map_location: str = "cpu") -> dict:
    """Load an Angular Steering artifact and validate its geometry."""
    import torch

    path = Path(path)
    artifact = torch.load(path, map_location=map_location, weights_only=False)
    if artifact.get("format") != ARTIFACT_FORMAT:
        raise ValueError(
            f"{path}: artifact format {artifact.get('format')!r}, "
            f"expected {ARTIFACT_FORMAT}"
        )
    if artifact.get("method") != "angular_steering":
        raise ValueError(f"{path}: not an Angular Steering artifact")
    for key in ("base_model", "variant", "basis", "sites"):
        if key not in artifact:
            raise ValueError(f"{path}: artifact is missing {key!r}")
    basis = artifact["basis"]
    if not isinstance(basis, dict) or "b1" not in basis or "b2" not in basis:
        raise ValueError(f"{path}: artifact has no two-vector basis")
    b1 = torch.as_tensor(basis["b1"])
    b2 = torch.as_tensor(basis["b2"])
    if b1.ndim != 1 or b2.shape != b1.shape:
        raise ValueError(f"{path}: angular basis has invalid shapes")
    if not artifact["sites"]:
        raise ValueError(f"{path}: artifact has no intervention sites")
    artifact["path"] = str(path)
    artifact["sha256"] = file_sha256(path)
    return artifact


def normalized_basis(first_direction, second_direction, eps: float = 1e-8):
    """Return the paper's Gram-Schmidt basis or reject a degenerate plane."""
    import torch

    b1 = torch.as_tensor(first_direction, dtype=torch.float32)
    b2_raw = torch.as_tensor(second_direction, dtype=torch.float32)
    n1 = b1.norm()
    if not torch.isfinite(n1) or float(n1) <= eps:
        raise ValueError("first angular-steering direction is degenerate")
    b1 = b1 / n1
    b2 = b2_raw - torch.dot(b2_raw, b1) * b1
    n2 = b2.norm()
    if not torch.isfinite(n2) or float(n2) <= eps:
        raise ValueError("second direction does not define a 2D steering plane")
    return b1, b2 / n2


def angular_transform(hidden, b1, b2, angle_degrees: float, adaptive: bool = True):
    """Rotate every token's projection onto ``span(b1, b2)`` to one angle.

    The component orthogonal to the plane and the magnitude inside the plane are
    preserved.  In adaptive mode, only tokens with positive projection on the
    source-feature axis ``b1`` are changed, matching equation 3 of the paper.
    """
    import torch

    work = hidden.to(torch.float32)
    axis1 = b1.to(device=hidden.device, dtype=torch.float32)
    axis2 = b2.to(device=hidden.device, dtype=torch.float32)
    coeff1 = torch.einsum("...h,h->...", work, axis1)
    coeff2 = torch.einsum("...h,h->...", work, axis2)
    projection = coeff1.unsqueeze(-1) * axis1 + coeff2.unsqueeze(-1) * axis2
    radius = torch.sqrt(coeff1.square() + coeff2.square()).unsqueeze(-1)
    theta = math.radians(float(angle_degrees))
    target_axis = math.cos(theta) * axis1 + math.sin(theta) * axis2
    change = radius * target_axis - projection
    if adaptive:
        change = change * (coeff1 > 0).to(change.dtype).unsqueeze(-1)
    return (work + change).to(hidden.dtype)


def _normalization_sites(model, site_specs: list[dict]):
    """Resolve recorded Llama normalization sites without relying on module names."""
    layers = decoder_layers(model)
    resolved = []
    for site in site_specs:
        layer = int(site["layer"])
        kind = site["kind"]
        if layer < 1 or layer > len(layers):
            raise ValueError(f"angular site layer {layer} is out of range")
        attr = {
            "pre_attention": "input_layernorm",
            "pre_mlp": "post_attention_layernorm",
        }.get(kind)
        if attr is None:
            raise ValueError(f"unsupported angular site kind {kind!r}")
        block = layers[layer - 1]
        if not hasattr(block, attr):
            raise AttributeError(f"decoder layer {layer} has no {attr}")
        resolved.append((site, getattr(block, attr)))
    return resolved


@contextmanager
def apply_angular_steering(model, artifact: dict, spec: AngularSpec):
    """Apply Angular Steering after every recorded pre-Attention/pre-MLP norm."""
    import torch

    basis = artifact["basis"]
    b1, b2 = normalized_basis(basis["b1"], basis["b2"])
    handles = []

    def hook(_module, _args, output):
        return angular_transform(output, b1, b2, spec.angle_degrees, spec.adaptive)

    try:
        for _site, module in _normalization_sites(model, artifact["sites"]):
            handles.append(module.register_forward_hook(hook))
        with torch.no_grad():
            yield
    finally:
        for handle in handles:
            handle.remove()
