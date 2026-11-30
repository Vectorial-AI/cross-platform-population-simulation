"""Residual Prompt Tuning, DePT, and ADePT for a frozen causal LM.

The published evaluations primarily use classification-style tasks. This
module preserves their prompt parameterisations while adapting
them to conditional generation: token-embedding offsets are applied only to
the conditioning context during training. At inference every supplied token is
conditioning context, while newly decoded tokens use the frozen embedding
unchanged. This avoids a train/inference mismatch in an autoregressive model.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

METHODS = ("residual_prompt", "dept_prompt", "adept_prompt")


@dataclass(frozen=True)
class AdvancedPromptConfig:
    method: str
    hidden_size: int
    n_virtual_tokens: int = 16
    rank: int = 8
    max_positions: int = 768
    offset_alpha: float = 8.0
    residual_bottleneck: int = 64

    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown prompt method {self.method!r}; choose from {METHODS}")
        if self.hidden_size < 1 or self.n_virtual_tokens < 1:
            raise ValueError("hidden_size and n_virtual_tokens must be positive")
        if self.rank < 1 or self.max_positions < 1:
            raise ValueError("rank and max_positions must be positive")
        if self.residual_bottleneck < 1:
            raise ValueError("residual_bottleneck must be positive")


class PromptAdapter(torch.nn.Module):
    """Produce virtual tokens and, for DePT/ADePT, input-embedding offsets."""

    def __init__(self, config: AdvancedPromptConfig):
        super().__init__()
        config.validate()
        self.adapter_config = config
        width = config.hidden_size
        self.prompt = torch.nn.Parameter(
            torch.empty(config.n_virtual_tokens, width, dtype=torch.float32)
        )
        torch.nn.init.normal_(self.prompt, std=0.02)

        if config.method == "residual_prompt":
            self.residual_down = torch.nn.Linear(width, config.residual_bottleneck)
            self.residual_up = torch.nn.Linear(config.residual_bottleneck, width)
            # Start at ordinary prompt tuning, then learn a residual away from it.
            torch.nn.init.zeros_(self.residual_up.weight)
            torch.nn.init.zeros_(self.residual_up.bias)
        elif config.method == "dept_prompt":
            self.position_a = torch.nn.Parameter(
                torch.empty(config.max_positions, config.rank)
            )
            self.position_b = torch.nn.Parameter(torch.zeros(config.rank, width))
            torch.nn.init.kaiming_uniform_(self.position_a, a=math.sqrt(5))
        elif config.method == "adept_prompt":
            self.token_down = torch.nn.Linear(width, config.rank)
            self.token_up = torch.nn.Linear(config.rank, width)
            torch.nn.init.zeros_(self.token_up.weight)
            torch.nn.init.zeros_(self.token_up.bias)

    @property
    def scale(self) -> float:
        return self.adapter_config.offset_alpha / math.sqrt(self.adapter_config.rank)

    def effective_prompt(self) -> torch.Tensor:
        if self.adapter_config.method == "residual_prompt":
            return self.prompt + self.residual_up(torch.relu(self.residual_down(self.prompt)))
        return self.prompt

    def adapt_embeddings(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a method's offset to real, conditioning tokens only.

        ``context_mask`` is ``labels == -100`` during training and equals the
        attention mask at inference. Padding therefore never receives an
        offset, and target tokens cannot leak through an adapter unavailable at
        autoregressive inference time.
        """
        active = attention_mask.bool() & context_mask.bool()
        work = embeddings.float()
        method = self.adapter_config.method
        if method == "dept_prompt":
            # Positions are counted over non-padding tokens, so left padding in
            # batched inference has the same offsets as an unpadded example.
            positions = attention_mask.long().cumsum(dim=1) - 1
            positions = positions.clamp(min=0)
            if bool((positions[active] >= self.adapter_config.max_positions).any()):
                raise ValueError(
                    "DePT input exceeds max_positions; truncate it or train with a "
                    "larger --max-length"
                )
            a = self.position_a[positions]
            delta = torch.matmul(a, self.position_b) * self.scale
        elif method == "adept_prompt":
            delta = self.token_up(torch.relu(self.token_down(work))) * self.scale
        else:
            return embeddings
        return (work + delta * active.unsqueeze(-1)).to(embeddings.dtype)

    def prepare_inputs(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if labels is None:
            context_mask = attention_mask.bool()
        else:
            context_mask = labels.eq(-100) & attention_mask.bool()
        embeddings = self.adapt_embeddings(embeddings, attention_mask, context_mask)

        batch = embeddings.shape[0]
        prompt = self.effective_prompt().to(embeddings.dtype)
        prompt = prompt.unsqueeze(0).expand(batch, -1, -1)
        inputs_embeds = torch.cat((prompt, embeddings), dim=1)
        prompt_mask = torch.ones(
            batch,
            self.adapter_config.n_virtual_tokens,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        full_attention = torch.cat((prompt_mask, attention_mask), dim=1)
        full_labels = None
        if labels is not None:
            prompt_labels = torch.full(
                (batch, self.adapter_config.n_virtual_tokens),
                -100,
                dtype=labels.dtype,
                device=labels.device,
            )
            full_labels = torch.cat((prompt_labels, labels), dim=1)
        return inputs_embeds, full_attention, full_labels

    def training_parameter_groups(self) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
        """Return prompt and auxiliary parameters for their separate learning rates."""
        prompt = [self.prompt]
        auxiliary = [p for name, p in self.named_parameters() if name != "prompt"]
        return prompt, auxiliary

    def inference_state_dict(self) -> dict[str, torch.Tensor]:
        """Discard Residual Prompt Tuning's training-only MLP after projection."""
        if self.adapter_config.method == "residual_prompt":
            return {"prompt": self.effective_prompt().detach().cpu()}
        return {key: value.detach().cpu() for key, value in self.state_dict().items()}

    def save_adapter(self, directory: Path, *, inference_only: bool = True) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        state = self.inference_state_dict() if inference_only else {
            key: value.detach().cpu() for key, value in self.state_dict().items()
        }
        torch.save(state, directory / "adapter.pt")
        (directory / "adapter_config.json").write_text(
            json.dumps(asdict(self.adapter_config), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def load_adapter(self, directory: Path) -> None:
        state = torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True)
        if self.adapter_config.method == "residual_prompt" and set(state) == {"prompt"}:
            with torch.no_grad():
                self.prompt.copy_(state["prompt"])
                self.residual_up.weight.zero_()
                self.residual_up.bias.zero_()
            return
        self.load_state_dict(state)


class AdvancedPromptModel(torch.nn.Module):
    """Frozen causal LM wrapper that injects a :class:`PromptAdapter`."""

    def __init__(self, base_model: torch.nn.Module, adapter: PromptAdapter):
        super().__init__()
        self.base_model = base_model
        self.adapter = adapter
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)

    @property
    def config(self):
        return self.base_model.config

    @property
    def device(self):
        return next(self.base_model.parameters()).device

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        embeddings = self.base_model.get_input_embeddings()(input_ids)
        inputs_embeds, attention_mask, labels = self.adapter.prepare_inputs(
            embeddings, attention_mask, labels
        )
        return self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

    def generate(self, input_ids, attention_mask, **kwargs):
        embeddings = self.base_model.get_input_embeddings()(input_ids)
        inputs_embeds, attention_mask, _ = self.adapter.prepare_inputs(
            embeddings, attention_mask
        )
        # ``generate`` uses these placeholder ids only to build the returned
        # sequence; the prefill itself uses ``inputs_embeds``. Including one id
        # per virtual token makes the return shape unambiguous across
        # transformers versions, so the caller can always slice the full input.
        placeholders = torch.zeros(
            input_ids.shape[0],
            self.adapter.adapter_config.n_virtual_tokens,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        generation_ids = torch.cat((placeholders, input_ids), dim=1)
        return self.base_model.generate(
            input_ids=generation_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **kwargs,
        )
