"""Angular Steering for LinkedIn-to-Reddit post transfer."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from ..config import PROJECT_ROOT
from ..data.build_training import DEV_SELECTION_CAVEAT
from ..data.schema import TransferOutput
from ..methods.angular_steering.runtime import AngularSpec
from ..methods.steering.generate import GenConfig
from .base import register
from .conditioning import InferenceConditioner
from .steering import SteeringTransfer

log = logging.getLogger(__name__)

DEFAULT_VARIANT = "target_lm"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "runs" / "angular_steering"
ENV_ARTIFACT = "HARNESS_ANGULAR_STEERING_ARTIFACT"
ENV_VARIANT = "HARNESS_ANGULAR_STEERING_VARIANT"
ENV_ANGLE = "HARNESS_ANGULAR_STEERING_ANGLE"
ENV_ADAPTIVE = "HARNESS_ANGULAR_STEERING_ADAPTIVE"


def _selected(path: Path, variant: str) -> dict:
    chosen = path.parent / f"chosen.angular_steering.{variant}.json"
    if not chosen.exists():
        return {}
    try:
        return json.loads(chosen.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable %s: %s", chosen, exc)
        return {}


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"expected a boolean, got {value!r}")


@register("angular_steering")
class AngularSteeringTransfer(SteeringTransfer):
    """Rotate normalized activations in a fitted, fixed two-dimensional plane."""

    name = "angular_steering"

    def __init__(
        self,
        variant: str | None = None,
        artifact: str | Path | None = None,
        angle_degrees: float | None = None,
        adaptive: bool | None = None,
        n_samples: int = 1,
        max_new_tokens: int = 320,
        temperature: float = 1.0,
        source_chars: int | None = None,
        batch_size: int = 4,
        load_in_4bit: bool = True,
        seed: int = 0,
        name: str | None = None,
        inference_mode: str | None = None,
        aspect_profile_file: str | os.PathLike | None = None,
        **_ignored,
    ):
        self.variant = variant or os.environ.get(ENV_VARIANT) or DEFAULT_VARIANT
        self.artifact_path = Path(
            artifact
            or os.environ.get(ENV_ARTIFACT)
            or DEFAULT_ARTIFACT_DIR / f"angular_steering.{self.variant}.pt"
        )
        self.selected_on_dev = _selected(self.artifact_path, self.variant) or None
        raw_angle = angle_degrees
        if raw_angle is None:
            raw_angle = os.environ.get(ENV_ANGLE)
        if raw_angle is None and self.selected_on_dev:
            raw_angle = self.selected_on_dev.get("angle_degrees")
        self.angle_degrees = float(180.0 if raw_angle is None else raw_angle) % 360.0
        selected_adaptive = (
            self.selected_on_dev.get("adaptive") if self.selected_on_dev else None
        )
        self.adaptive = (
            bool(adaptive)
            if adaptive is not None
            else _env_bool(os.environ.get(ENV_ADAPTIVE), True if selected_adaptive is None else bool(selected_adaptive))
        )
        if self.selected_on_dev is None:
            log.warning(
                "%s: no chosen.angular_steering.%s.json beside %s; using "
                "unselected angle=%s adaptive=%s",
                self.name,
                self.variant,
                self.artifact_path,
                self.angle_degrees,
                self.adaptive,
            )
        self.n_samples = max(1, int(n_samples))
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.source_chars = int(source_chars) if source_chars is not None else None
        self.batch_size = int(batch_size)
        self.load_in_4bit = bool(load_in_4bit)
        self.seed = int(seed)
        self.conditioner = InferenceConditioner(
            mode=inference_mode,
            aspect_profile_file=aspect_profile_file,
            seed=self.seed,
        )
        if name:
            self.name = name
        self._artifact: dict | None = None
        self._gen = None
        self._load_error: str | None = None

    def _spec(self) -> AngularSpec:
        return AngularSpec(
            angle_degrees=self.angle_degrees,
            adaptive=self.adaptive,
            source={
                "artifact": str(self.artifact_path),
                "variant": self.variant,
                "selected_on_dev": bool(self.selected_on_dev),
            },
        )

    def _ensure_artifact(self) -> bool:
        if self._artifact is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from ..methods.angular_steering.runtime import load_artifact

            if not self.artifact_path.exists():
                raise FileNotFoundError(
                    f"{self.artifact_path} not found; fit it with "
                    "transfer_eval.methods.angular_steering.fit"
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
        except Exception as exc:  # noqa: BLE001 - failures become output records
            self._load_error = f"{type(exc).__name__}: {exc}"
            log.error("%s: could not load angular artifact: %s", self.name, self._load_error)
            return False

    def _ensure_loaded(self) -> bool:
        if self._gen is not None:
            return True
        if not self._ensure_artifact():
            return False
        try:
            from ..methods.angular_steering.generate import AngularGenerator

            self._gen = AngularGenerator(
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
        except Exception as exc:  # noqa: BLE001 - failures become output records
            self._load_error = f"{type(exc).__name__}: {exc}"
            log.error("%s: could not load angular model: %s", self.name, self._load_error)
            return False

    def describe(self) -> dict:
        self._ensure_artifact()
        artifact = self._artifact or {}
        return {
            "name": self.name,
            "class": type(self).__name__,
            "method": "Adaptive Angular Steering",
            "paper": artifact.get("paper", "https://arxiv.org/abs/2510.26243"),
            "variant": self.variant,
            "artifact": str(self.artifact_path),
            "artifact_sha256": artifact.get("sha256"),
            "base_model": artifact.get("base_model"),
            "initial_adapter": artifact.get("initial_adapter"),
            "load_in_4bit": self.load_in_4bit,
            "angle_degrees": self.angle_degrees,
            "adaptive": self.adaptive,
            "intervention_sites": artifact.get("sites"),
            "direction_orientation": artifact.get("direction_orientation"),
            "selected_candidate": artifact.get("selected_candidate"),
            "n_samples": self.n_samples,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "selected_on_dev": self.selected_on_dev,
            "fit_config": artifact.get("fit_config"),
            "counts": artifact.get("counts"),
            "source_chars": self.source_chars,
            "chat_wrapped": True,
            "inference_conditioning": self.conditioner.describe(),
            "load_error": self._load_error,
            "caveats": [
                DEV_SELECTION_CAVEAT,
                "The target angle and adaptive setting require selection on the dev split. "
                "The 180-degree fallback is an unselected geometric starting point.",
                "The fixed plane is fitted only on authentic train posts. LinkedIn-minus-Reddit "
                "orients the adaptive mask toward source-like tokens.",
            ],
        }

    def _failed(self, tasks, reason: str) -> list[TransferOutput]:
        return [
            TransferOutput(
                task_id=task.task_id,
                cell_id=task.cell_id,
                transfer_fn=self.name,
                output_text="",
                meta={
                    "ok": False,
                    "error": reason,
                    "sample_index": draw,
                    "variant": self.variant,
                    "angle_degrees": self.angle_degrees,
                    "adaptive": self.adaptive,
                    **self.conditioner.task_metadata(task),
                },
            )
            for task in tasks
            for draw in range(self.n_samples)
        ]

    def run(self, tasks, corpus) -> list[TransferOutput]:
        del corpus
        if not self._ensure_loaded():
            return self._failed(tasks, self._load_error or "load_failed")
        items, runnable_indices, prompt_errors = self._items(tasks)
        runnable_position = {
            task_index: pos for pos, task_index in enumerate(runnable_indices)
        }
        spec = self._spec()
        draws = []
        for draw in range(self.n_samples):
            try:
                draws.append(self._gen.generate(items, spec, draw=draw))
            except Exception as exc:  # noqa: BLE001 - never drop a task
                draws.append(
                    [
                        {
                            "text": "",
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "steering": {},
                        }
                        for _item in items
                    ]
                )
        outputs = []
        for index, task in enumerate(tasks):
            for draw in range(self.n_samples):
                if index in prompt_errors:
                    result = {
                        "text": "",
                        "ok": False,
                        "error": prompt_errors[index],
                        "steering": {},
                    }
                else:
                    result = draws[draw][runnable_position[index]]
                outputs.append(
                    TransferOutput(
                        task_id=task.task_id,
                        cell_id=task.cell_id,
                        transfer_fn=self.name,
                        output_text=result["text"] if result["ok"] else "",
                        meta={
                            "ok": result["ok"],
                            "error": result["error"],
                            "sample_index": draw,
                            "variant": self.variant,
                            "angle_degrees": self.angle_degrees,
                            "adaptive": self.adaptive,
                            **self.conditioner.task_metadata(task),
                            **result["steering"],
                        },
                    )
                )
        return outputs
