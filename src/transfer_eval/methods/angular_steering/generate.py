"""Local generation under an Angular Steering plane."""

from __future__ import annotations

import logging

from ..lora.prompting import wrap_prompt
from ..steering.generate import SteeredGenerator, clean_continuation
from .runtime import AngularSpec, apply_angular_steering

log = logging.getLogger(__name__)


class AngularGenerator(SteeredGenerator):
    """Reuse model loading and batching while replacing the intervention."""

    def load(self) -> None:
        super().load()
        basis = self.artifact["basis"]
        basis["b1"] = basis["b1"].to(self.model.device)
        basis["b2"] = basis["b2"].to(self.model.device)

    def _generate_batch(self, prompts: list[str], draw: int, spec: AngularSpec) -> list[str]:
        import torch

        encoded = self.tok(
            [wrap_prompt(self.tok, prompt) for prompt in prompts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.max_prompt_tokens,
        ).to(self.model.device)
        torch.manual_seed(self.cfg.seed + 1_000_003 * draw + len(prompts))
        with apply_angular_steering(self.model, self.artifact, spec):
            output = self.model.generate(
                **encoded,
                do_sample=self.cfg.temperature > 0,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_new_tokens=self.cfg.max_new_tokens,
                pad_token_id=self.tok.pad_token_id,
            )
        continuation = output[:, encoded["input_ids"].shape[1] :]
        return [
            clean_continuation(text)
            for text in self.tok.batch_decode(continuation, skip_special_tokens=True)
        ]

    def generate(self, items: list[dict], spec: AngularSpec, draw: int = 0) -> list[dict]:
        if self.model is None:
            self.load()
        results = []
        for start in range(0, len(items), self.cfg.batch_size):
            chunk = items[start : start + self.cfg.batch_size]
            try:
                texts = self._generate_batch([item["prompt"] for item in chunk], draw, spec)
                results.extend(
                    {
                        "text": text,
                        "ok": bool(text.strip()),
                        "error": None if text.strip() else "empty_generation",
                        "steering": {
                            "angle_degrees": spec.angle_degrees,
                            "adaptive": spec.adaptive,
                        },
                    }
                    for text in texts
                )
            except Exception as exc:  # noqa: BLE001 - every task must yield a record
                log.warning("angular generation failed for %d prompts: %s", len(chunk), exc)
                results.extend(
                    {
                        "text": "",
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "steering": {
                            "angle_degrees": spec.angle_degrees,
                            "adaptive": spec.adaptive,
                        },
                    }
                    for _item in chunk
                )
        return results
