"""Artifact validation and dynamic steering hooks for DSAS.

The implementation follows Ferrando et al., *Dynamically Scaled Activation
Steering* (arXiv:2512.03661).  A layer-wise logistic classifier ``h_l`` predicts
whether each activation is source-like.  For the additive CAA transform used by
this harness, equation 3.4 reduces to

    T_DSAS(t) = t + h_l(t) * delta_l

where ``delta_l`` already contains the global strength lambda and the same
residual-norm normalization used by the unconditional steering baseline.

This module remains importable without torch so registering the transfer
function does not require the optional local-model stack.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..steering.runtime import decoder_layers, file_sha256

ARTIFACT_FORMAT = 1
METHOD = "dsas"


def load_artifact(path: str | Path, map_location: str = "cpu") -> dict:
    """Load a DSAS artifact and validate all tensors used during inference."""
    import torch

    path = Path(path)
    artifact = torch.load(path, map_location=map_location, weights_only=False)
    if artifact.get("format") != ARTIFACT_FORMAT or artifact.get("method") != METHOD:
        raise ValueError(
            f"{path}: not a {METHOD} artifact format {ARTIFACT_FORMAT} "
            f"(got method={artifact.get('method')!r}, format={artifact.get('format')!r})"
        )
    for key in (
        "base_model",
        "variant",
        "hidden_size",
        "layers",
        "gates",
        "global",
        "act_norm",
    ):
        if key not in artifact:
            raise ValueError(f"{path}: artifact is missing {key!r}")

    hidden = int(artifact["hidden_size"])
    vector = artifact["global"].get("vector")
    if not isinstance(vector, torch.Tensor) or vector.ndim != 2 or vector.shape[1] != hidden:
        raise ValueError(f"{path}: global steering vector has an invalid shape")
    if len(artifact["act_norm"]) != vector.shape[0]:
        raise ValueError(f"{path}: act_norm and steering vector disagree on layer count")

    gates = artifact["gates"]
    for layer in artifact["layers"]:
        gate = gates.get(layer, gates.get(str(layer)))
        if gate is None:
            raise ValueError(f"{path}: no dynamic gate for layer {layer}")
        for tensor_name in ("theta", "center"):
            tensor = gate.get(tensor_name)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (hidden,):
                raise ValueError(
                    f"{path}: layer {layer} gate {tensor_name} must have shape ({hidden},)"
                )

    artifact["path"] = str(path)
    artifact["sha256"] = file_sha256(path)
    return artifact


def gate_for_layer(artifact: dict, layer: int) -> dict[str, Any]:
    """Return one normalized layer gate or raise on a missing configuration."""
    gate = artifact["gates"].get(layer, artifact["gates"].get(str(layer)))
    if gate is None:
        raise ValueError(f"DSAS artifact has no gate for layer {layer}")
    return gate


def dynamic_scale(hidden, gate: dict[str, Any]):
    """Evaluate ``sigmoid(theta.T @ (t - center) + bias)`` per token."""
    import torch

    theta = gate["theta"].to(device=hidden.device, dtype=torch.float32)
    center = gate["center"].to(device=hidden.device, dtype=torch.float32)
    logits = (hidden.to(torch.float32) - center).matmul(theta) + float(gate["bias"])
    return torch.sigmoid(logits)


@contextmanager
def apply_dynamic_steering(model, deltas: dict[int, Any], artifact: dict):
    """Apply a source-probability-scaled additive intervention at every token.

    Hooks fire during both prompt prefill and incremental decoding.  The gate is
    evaluated on the unmodified input to that layer's hook, and the same gate is
    shared across sequence positions exactly as in the paper's per-token rule.
    Layers whose cross-validated classifier accuracy fell below the configured
    threshold are deliberately skipped.
    """
    import torch

    layers = decoder_layers(model)
    handles = []

    def make_hook(delta, gate):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            scale = dynamic_scale(hidden, gate).unsqueeze(-1).to(hidden.dtype)
            shifted = hidden + scale * delta.to(device=hidden.device, dtype=hidden.dtype)
            if isinstance(output, tuple):
                return (shifted, *output[1:])
            return shifted

        return hook

    try:
        for layer, delta in deltas.items():
            gate = gate_for_layer(artifact, layer)
            if not bool(gate.get("enabled", True)):
                continue
            if layer < 1 or layer > len(layers):
                raise ValueError(f"layer {layer} out of range [1, {len(layers)}]")
            handles.append(
                layers[layer - 1].register_forward_hook(make_hook(delta, gate))
            )
        if deltas and not handles:
            requested = sorted(deltas)
            raise ValueError(
                "none of the requested DSAS layers passed the fitted gate threshold: "
                f"{requested}"
            )
        with torch.no_grad():
            yield
    finally:
        for handle in handles:
            handle.remove()
