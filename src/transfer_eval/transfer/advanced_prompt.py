"""Inference for Residual Prompt Tuning, DePT, and ADePT artifacts."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from ..methods.advanced_prompt.model import (
    AdvancedPromptConfig,
    AdvancedPromptModel,
    PromptAdapter,
)
from ..methods.lora.prompting import wrap_prompt
from .base import Corpus, register
from .lora import BASE_MODEL, LoraTransfer

log = logging.getLogger(__name__)


class AdvancedPromptTransfer(LoraTransfer):
    """Common runner; concrete subclasses pin the artifact's method name."""

    expected_method = ""
    env_key = ""

    def __init__(self, adapter_dir=None, n_samples: int | None = None, **kwargs):
        raw_adapter = adapter_dir or os.environ.get(self.env_key, "")
        if not raw_adapter:
            raise ValueError(
                f"{self.expected_method}: no adapter directory. Pass adapter_dir= or "
                f"set {self.env_key} to a training run's best/ directory."
            )
        directory = Path(raw_adapter).expanduser()
        for filename in ("adapter.pt", "adapter_config.json", "training_config.json"):
            if not (directory / filename).exists():
                raise FileNotFoundError(f"{directory} is missing {filename}")
        adapter_config = json.loads(
            (directory / "adapter_config.json").read_text(encoding="utf-8")
        )
        if adapter_config.get("method") != self.expected_method:
            raise ValueError(
                f"{directory} contains {adapter_config.get('method')!r}, not "
                f"{self.expected_method!r}"
            )
        super().__init__(
            adapter_dir=None,
            base_model=kwargs.pop("base_model", BASE_MODEL),
            base_only=True,
            n_samples=n_samples,
            **kwargs,
        )
        self.base_only = False
        self.adapter_dir = directory
        self.adapter_config = adapter_config
        self.training_config = self._read_training_config()

    def _load(self):
        if self._model is not None:
            return self._model, self._tokenizer

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quantization = None
        if self.four_bit:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            dtype=torch.bfloat16,
            quantization_config=quantization,
            device_map={"": 0} if torch.cuda.is_available() else None,
        )
        adapter = PromptAdapter(AdvancedPromptConfig(**self.adapter_config)).to(base.device)
        adapter.load_adapter(self.adapter_dir)
        model = AdvancedPromptModel(base, adapter)
        model.eval()
        self._model, self._tokenizer = model, tokenizer
        log.info(
            "%s loaded from %s (variant=%s)",
            self.expected_method, self.adapter_dir, self.variant,
        )
        return model, tokenizer

    @staticmethod
    def _middle_truncate(ids: list[int], limit: int) -> list[int]:
        if len(ids) <= limit:
            return ids
        head = limit // 2
        return ids[:head] + ids[-(limit - head):]

    def _generate(self, prompts: list[str], seed: int) -> list[str]:
        import torch

        model, tokenizer = self._load()
        limit = model.adapter.adapter_config.max_positions
        rows = [
            self._middle_truncate(
                tokenizer(
                    wrap_prompt(tokenizer, prompt), add_special_tokens=False
                )["input_ids"],
                limit,
            )
            for prompt in prompts
        ]
        encoded = tokenizer.pad(
            {"input_ids": rows}, padding=True, return_tensors="pt"
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        input_length = encoded["input_ids"].shape[1] + model.adapter.adapter_config.n_virtual_tokens
        torch.manual_seed(seed)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        if generated.shape[1] < input_length:
            raise RuntimeError(
                f"generate returned {generated.shape[1]} tokens for an input of "
                f"length {input_length}"
            )
        return [
            tokenizer.decode(row[input_length:], skip_special_tokens=True).strip()
            for row in generated
        ]

    def run(self, tasks, corpus: Corpus):
        outputs = super().run(tasks, corpus)
        for output in outputs:
            output.meta["prompt_method"] = self.expected_method
            output.meta["prompt_config"] = self.adapter_config
            output.meta.pop("lora_config", None)
        return outputs

    def describe(self) -> dict:
        description = super().describe()
        description.update(
            {
                "class": type(self).__name__,
                "method": self.expected_method,
                "prompt_config": self.adapter_config,
                "training_config": self.training_config,
            }
        )
        return description


@register("residual_prompt")
class ResidualPromptTransfer(AdvancedPromptTransfer):
    name = "residual_prompt"
    expected_method = "residual_prompt"
    env_key = "HARNESS_RESIDUAL_PROMPT_ADAPTER"


@register("dept_prompt")
class DePTTransfer(AdvancedPromptTransfer):
    name = "dept_prompt"
    expected_method = "dept_prompt"
    env_key = "HARNESS_DEPT_PROMPT_ADAPTER"


@register("adept_prompt")
class ADePTTransfer(AdvancedPromptTransfer):
    name = "adept_prompt"
    expected_method = "adept_prompt"
    env_key = "HARNESS_ADEPT_PROMPT_ADAPTER"
