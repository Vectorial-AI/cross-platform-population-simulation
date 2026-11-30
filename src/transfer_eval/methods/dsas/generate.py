"""Local generation with dynamically scaled activation steering."""

from __future__ import annotations

from ..steering.generate import SteeredGenerator
from .runtime import apply_dynamic_steering


class DSASGenerator(SteeredGenerator):
    """Reuse steering's loading/batching while replacing its static hook."""

    def load(self) -> None:
        """Load Llama, then place the small gate tensors beside its activations."""
        super().load()
        for gate in self.artifact["gates"].values():
            gate["theta"] = gate["theta"].to(self.model.device)
            gate["center"] = gate["center"].to(self.model.device)

    def _generate_batch(
        self, prompts: list[str], draw: int, deltas: dict | None = None
    ) -> list[str]:
        import torch

        from ..lora.prompting import wrap_prompt
        from ..steering.generate import clean_continuation

        enc = self.tok(
            [wrap_prompt(self.tok, prompt) for prompt in prompts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.max_prompt_tokens,
        ).to(self.model.device)
        torch.manual_seed(self.cfg.seed + 1_000_003 * draw + len(prompts))
        with apply_dynamic_steering(self.model, deltas or {}, self.artifact):
            output = self.model.generate(
                **enc,
                do_sample=self.cfg.temperature > 0,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_new_tokens=self.cfg.max_new_tokens,
                pad_token_id=self.tok.pad_token_id,
            )
        continuation = output[:, enc["input_ids"].shape[1] :]
        return [
            clean_continuation(text)
            for text in self.tok.batch_decode(continuation, skip_special_tokens=True)
        ]
