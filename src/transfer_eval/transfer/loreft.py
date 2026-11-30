"""LoReFT transfer function for generation and evaluation.

Training is performed by :mod:`transfer_eval.methods.loreft.train`. At
inference this class restores the frozen base model and the selected LoReFT
interventions, renders the same shared task prompt, and returns one recorded
output for every task and sample draw.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from ..methods.loreft.model import LoreftConfig, LoreftModel
from .base import Corpus, register
from .lora import BASE_MODEL, LoraTransfer

log = logging.getLogger(__name__)


@register("loreft")
class LoreftTransfer(LoraTransfer):
    """Generate with a trained low-rank representation intervention."""

    name = "loreft"

    def __init__(
        self,
        adapter_dir=None,
        n_samples: int | None = None,
        source_free: bool | None = None,
        inference_mode: str | None = None,
        aspect_profile_file=None,
        trait_profile_file=None,
        **kwargs,
    ):
        legacy_source_free = (
            source_free
            if source_free is not None
            else os.environ.get("HARNESS_LOREFT_SOURCE_FREE", "").lower()
            in {"1", "true", "yes"}
        )
        if legacy_source_free and inference_mode is None:
            inference_mode = "source_free"
        raw_adapter = adapter_dir or os.environ.get("HARNESS_LOREFT_ADAPTER", "")
        if not raw_adapter:
            raise ValueError(
                "loreft: no adapter directory. Pass adapter_dir= or set "
                "HARNESS_LOREFT_ADAPTER to a training run's best/ directory."
            )
        directory = Path(raw_adapter).expanduser()
        for filename in ("adapter.pt", "adapter_config.json"):
            if not (directory / filename).exists():
                raise FileNotFoundError(f"{directory} is missing {filename}")
        # Let the mature LoRA runner provide deterministic multi-draw sampling,
        # batching, failure recording, and shared prompt rendering. Its adapter
        # validation is bypassed by base_only and loading is replaced below.
        super().__init__(
            adapter_dir=None,
            base_model=kwargs.pop("base_model", BASE_MODEL),
            base_only=True,
            n_samples=n_samples,
            inference_mode=inference_mode,
            aspect_profile_file=aspect_profile_file,
            trait_profile_file=trait_profile_file,
            **kwargs,
        )
        self.base_only = False
        self.adapter_dir = directory
        self.training_config = self._read_training_config()
        v4_context = os.environ.get("VECTORIAL_V4_SOURCE_CONTEXT")
        v4_full_context = os.environ.get("VECTORIAL_V4_FULL_CONTEXT")
        if v4_context and v4_full_context:
            raise ValueError("Choose one V4 source context")
        if v4_full_context:
            from .v4_full_conditioning import V4FullConditioner

            self.conditioner = V4FullConditioner(
                v4_full_context, self.variant, os.environ["VECTORIAL_V4_STYLE"]
            )
        elif v4_context:
            from .v4_conditioning import V4Conditioner

            self.conditioner = V4Conditioner(
                v4_context, self.variant, os.environ["VECTORIAL_V4_STYLE"]
            )
        self.source_free = not self.conditioner.includes_source
        if self.conditioner.includes_aspects and self.variant != "target_lm_aspect":
            raise ValueError(
                "aspect-conditioned LoReFT inference requires a target_lm_aspect "
                "adapter; "
                f"this artifact records variant={self.variant!r}"
            )
        if self.conditioner.includes_traits and self.variant not in {"target_lm_trait", "target_lm_trait_full", "target_lm_trait_short"}:
            raise ValueError(
                "trait-conditioned LoReFT inference requires a target_lm_trait adapter; "
                f"this artifact records variant={self.variant!r}"
            )

    def _load(self):
        if self._model is not None:
            return self._model, self._tokenizer

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant = None
        if self.four_bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            dtype=torch.bfloat16,
            quantization_config=quant,
            device_map={"": 0} if torch.cuda.is_available() else None,
        )
        config_data = json.loads(
            (self.adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
        )
        config_data["layers"] = tuple(config_data["layers"])
        model = LoreftModel(base, LoreftConfig(**config_data))
        model.load_adapter(self.adapter_dir)
        model.eval()
        self._model, self._tokenizer = model, tokenizer
        return model, tokenizer

    def _generate(self, prompts: list[str], seed: int) -> list[str]:
        import torch

        from ..methods.lora.prompting import wrap_prompt

        model, tokenizer = self._load()
        texts = [wrap_prompt(tokenizer, prompt) for prompt in prompts]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        prompt_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        if (self.conditioner.describe().get("v4") or self.conditioner.describe().get("v4_full")) and (
            max(prompt_lengths) > 512 or self.max_new_tokens > 255
        ):
            raise ValueError("V4 inference token budget exceeded")
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        torch.manual_seed(seed)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                intervention_prompt_lengths=prompt_lengths,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        return [text.strip() for text in tokenizer.batch_decode(
            new_tokens.cpu(), skip_special_tokens=True
        )]

    def run(self, tasks, corpus: Corpus):
        outputs = super().run(tasks, corpus)
        for output in outputs:
            output.meta["loreft_config"] = output.meta.pop("lora_config", None)
        return outputs

    def describe(self) -> dict:
        description = super().describe()
        description["class"] = type(self).__name__
        description["loreft_config"] = self.training_config.get("config")
        description.pop("training_config", None)
        return description
