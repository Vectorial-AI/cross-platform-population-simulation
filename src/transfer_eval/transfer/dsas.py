"""Dynamically scaled CAA steering for local Llama generation."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from ..config import PROJECT_ROOT
from ..data.build_training import DEV_SELECTION_CAVEAT
from ..methods.steering.generate import GenConfig
from .base import register
from .steering import SteeringTransfer

log = logging.getLogger(__name__)

DEFAULT_VARIANT = "target_lm"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "runs/dsas"
ENV_ARTIFACT = "HARNESS_DSAS_ARTIFACT"
ENV_VARIANT = "HARNESS_DSAS_VARIANT"
ENV_ALPHA = "HARNESS_DSAS_ALPHA"
ENV_LAYERS = "HARNESS_DSAS_LAYERS"


@register("dsas")
class DSASTransfer(SteeringTransfer):
    """Apply CAA with a paper-style layer- and token-dependent logistic gate."""

    name = "dsas"

    def __init__(
        self,
        variant: str | None = None,
        artifact: str | Path | None = None,
        layer: int | str | None = None,
        alpha: float | None = None,
        n_samples: int = 1,
        **kwargs,
    ):
        resolved_variant = variant or os.environ.get(ENV_VARIANT) or DEFAULT_VARIANT
        resolved_artifact = Path(
            artifact
            or os.environ.get(ENV_ARTIFACT)
            or DEFAULT_ARTIFACT_DIR / f"dsas.{resolved_variant}.pt"
        )
        resolved_layer = layer if layer is not None else os.environ.get(ENV_LAYERS)
        raw_alpha = alpha if alpha is not None else os.environ.get(ENV_ALPHA)
        resolved_alpha = float(raw_alpha) if raw_alpha is not None else None
        super().__init__(
            variant=resolved_variant,
            artifact=resolved_artifact,
            layer=resolved_layer,
            alpha=resolved_alpha,
            n_samples=n_samples,
            **kwargs,
        )

    def _ensure_artifact(self) -> bool:
        if self._artifact is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from ..methods.dsas.runtime import load_artifact

            if not self.artifact_path.exists():
                raise FileNotFoundError(
                    f"{self.artifact_path} not found; fit it with "
                    "transfer_eval.methods.dsas.train"
                )
            self._artifact = load_artifact(self.artifact_path)
            fitted = self._artifact.get("variant")
            if fitted and fitted != self.variant:
                log.warning(
                    "%s: artifact was fitted on %s, not %s; using %s",
                    self.name,
                    fitted,
                    self.variant,
                    fitted,
                )
                self.variant = fitted
            return True
        except Exception as exc:  # noqa: BLE001 - failures must become outputs
            self._load_error = f"{type(exc).__name__}: {exc}"
            log.error("%s: could not load DSAS artifact: %s", self.name, self._load_error)
            return False

    def _ensure_loaded(self) -> bool:
        if self._gen is not None:
            return True
        if not self._ensure_artifact():
            return False
        try:
            from ..methods.dsas.generate import DSASGenerator

            self._gen = DSASGenerator(
                self._artifact,
                GenConfig(
                    model_id=self._artifact["base_model"],
                    load_in_4bit=self.load_in_4bit,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    batch_size=self.batch_size,
                    seed=self.seed,
                    initial_adapter=self._artifact.get("initial_adapter"),
                ),
            )
            self._gen.load()
            return True
        except Exception as exc:  # noqa: BLE001 - failures must become outputs
            self._load_error = f"{type(exc).__name__}: {exc}"
            log.error("%s: could not load DSAS model: %s", self.name, self._load_error)
            return False

    def describe(self) -> dict:
        description = super().describe()
        artifact = self._artifact or {}
        gates = artifact.get("gates", {})
        requested = [
            gates.get(layer, gates.get(str(layer))) for layer in self.layers
        ]
        description.update(
            {
                "method": "CAA + Dynamically Scaled Activation Steering",
                "paper": artifact.get("paper", "https://arxiv.org/abs/2512.03661"),
                "dynamic_gate": {
                    "source_class": artifact.get("source_platform"),
                    "control_class": artifact.get("control_platform"),
                    "formula": "sigmoid(theta.T @ (activation - center) + bias)",
                    "pca_dim": artifact.get("fit_config", {}).get("pca_dim"),
                    "accuracy_threshold": artifact.get("fit_config", {}).get(
                        "accuracy_threshold"
                    ),
                    "requested_layer_cv_accuracy": {
                        str(layer): gate.get("cv_accuracy") if gate else None
                        for layer, gate in zip(self.layers, requested, strict=True)
                    },
                    "requested_layer_enabled": {
                        str(layer): bool(gate.get("enabled")) if gate else False
                        for layer, gate in zip(self.layers, requested, strict=True)
                    },
                },
                "source_steering_artifact": artifact.get("steering_artifact"),
                "caveats": [
                    DEV_SELECTION_CAVEAT,
                    "The DSAS gates use LinkedIn as the source class and Reddit as "
                    "the control class. Reddit therefore supplies both the desired "
                    "CAA direction and the no-longer-needs-steering gate examples.",
                    "The implementation scales the harness's residual-stream CAA "
                    "intervention; the paper is method-agnostic and reports its main "
                    "language experiments at attention-output intervention sites.",
                    "The global strength and layer set need validation selection. "
                    "Unselected defaults are not study results.",
                ],
            }
        )
        return description

    def run(self, tasks, corpus):
        outputs = super().run(tasks, corpus)
        artifact = self._artifact or {}
        gates = artifact.get("gates", {})
        for output in outputs:
            output.meta["dynamic_scaling"] = {
                "kind": "DSAS logistic source-probability gate",
                "source_class": artifact.get("source_platform"),
                "control_class": artifact.get("control_platform"),
                "enabled_layers": [
                    layer
                    for layer in self.layers
                    if bool(
                        (gates.get(layer, gates.get(str(layer))) or {}).get("enabled")
                    )
                ],
            }
        return outputs
