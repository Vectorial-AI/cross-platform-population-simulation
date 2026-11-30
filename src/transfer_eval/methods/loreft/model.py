"""A small, dependency-free implementation of the LoReFT intervention.

The intervention is equation (3) of Wu et al. (2024)::

    h' = h + R (W h + b - R^T h)

``R`` has orthonormal columns and maps the learned rank-dimensional edit back
to the model width.  Hooks apply the edit only to configured prompt positions;
the frozen transformer is otherwise unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class LoreftConfig:
    layers: tuple[int, ...]
    rank: int = 4
    first_n: int = 1
    last_n: int = 1
    dropout: float = 0.0

    def validate(self, num_hidden_layers: int) -> None:
        if not self.layers:
            raise ValueError("LoReFT needs at least one intervention layer")
        if self.rank < 1:
            raise ValueError("rank must be positive")
        if self.first_n < 0 or self.last_n < 0 or self.first_n + self.last_n == 0:
            raise ValueError("at least one of first_n or last_n must be positive")
        bad = [layer for layer in self.layers if not 0 <= layer < num_hidden_layers]
        if bad:
            raise ValueError(f"intervention layers out of range: {bad}")


class LoreftIntervention(torch.nn.Module):
    """The paper's orthogonal low-rank affine residual intervention."""

    def __init__(
        self,
        width: int,
        rank: int,
        dropout: float = 0.0,
        dtype=torch.bfloat16,
        device=None,
    ):
        super().__init__()
        # QR initialization is unavailable for CPU bfloat16. More importantly,
        # the paper's reference implementation keeps the orthogonal rotation
        # in float32 for stable parametrization while the affine target map uses
        # the model's compute dtype.
        self.rotate = ThinOrthogonalMatrix(width, rank, device=device)
        self.learned_source = torch.nn.Linear(
            width, rank, bias=True, dtype=dtype, device=device
        )
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        source_work = hidden.to(self.learned_source.weight.dtype)
        raw = self.rotate.raw_weight
        if not self.training and not torch.is_grad_enabled():
            key = (raw._version, raw.device, raw.dtype, raw.data_ptr())
            if getattr(self, '_rotation_cache_key', None) != key:
                self._rotation_cache = self.rotate.weight
                self._rotation_cache_key = key
            rotation = self._rotation_cache
        else:
            rotation = self.rotate.weight
        rotate_work = hidden.to(rotation.dtype)
        projected = torch.nn.functional.linear(rotate_work, rotation.T)
        target = self.learned_source(source_work).to(projected.dtype)
        delta = target - projected
        edited = rotate_work + torch.nn.functional.linear(delta, rotation)
        return self.dropout(edited).to(hidden.dtype)


class ThinOrthogonalMatrix(torch.nn.Module):
    """A compact trainable matrix whose exposed columns are orthonormal.

    ``torch.nn.utils.parametrizations.orthogonal`` stores a ``width × width``
    basis buffer even when the learned matrix is only ``width × rank``. At
    width 4096 over 32 layers that made a rank-4 adapter exceed 2 GB. Thin QR
    stores only the low-rank parameter and enforces the same column constraint.
    """

    def __init__(self, width: int, rank: int, device=None):
        super().__init__()
        self.raw_weight = torch.nn.Parameter(
            torch.empty(width, rank, dtype=torch.float32, device=device)
        )
        torch.nn.init.orthogonal_(self.raw_weight)

    @property
    def weight(self) -> torch.Tensor:
        return torch.linalg.qr(self.raw_weight, mode="reduced").Q


def prompt_positions(prompt_length: int, first_n: int, last_n: int) -> list[int]:
    """Return disjoint prefix/suffix positions, including very short prompts."""
    if prompt_length <= 0:
        return []
    # This is the short-input rule in section 4.1 of the paper.
    prefix = min(first_n, prompt_length // 2) if first_n and last_n else min(first_n, prompt_length)
    suffix = min(last_n, prompt_length - prefix)
    return list(range(prefix)) + list(range(prompt_length - suffix, prompt_length))


class LoreftModel(torch.nn.Module):
    """Wrap a Hugging Face causal LM and intervene on its residual stream."""

    def __init__(self, base_model: torch.nn.Module, config: LoreftConfig):
        super().__init__()
        self.base_model = base_model
        config.validate(base_model.config.num_hidden_layers)
        self.loreft_config = config
        width = base_model.config.hidden_size
        dtype = next(base_model.parameters()).dtype
        device = base_model.device
        self.interventions = torch.nn.ModuleDict(
            {
                str(layer): LoreftIntervention(
                    width, config.rank, config.dropout, dtype, device
                )
                for layer in config.layers
            }
        )
        self._prompt_lengths: Sequence[int] | None = None
        self._left_padded = False
        self._enabled = True
        self._handles = [
            base_model.model.layers[layer].register_forward_hook(self._hook(str(layer)))
            for layer in config.layers
        ]

    @property
    def config(self):
        return self.base_model.config

    def _hook(self, key: str):
        def apply(_module, _inputs, output):
            if not self._enabled or self._prompt_lengths is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            if self._left_padded and hidden.shape[1] == 1 and all(int(n) > 1 for n in self._prompt_lengths):
                return output
            rows, columns = [], []
            for row, length in enumerate(self._prompt_lengths):
                # During cached generation only the new token (sequence length
                # one) is forwarded. LoReFT is a prompt intervention, so it is
                # deliberately inactive on those decoding calls.
                if self._left_padded and hidden.shape[1] < int(length):
                    continue
                positions = prompt_positions(
                    int(length), self.loreft_config.first_n, self.loreft_config.last_n
                )
                if positions:
                    if self._left_padded:
                        offset = hidden.shape[1] - int(length)
                        positions = [position + offset for position in positions]
                    rows.extend([row] * len(positions))
                    columns.extend(positions)
            if not rows:
                return output
            edited = hidden.clone()
            if rows:
                row_index = torch.tensor(rows, device=hidden.device)
                column_index = torch.tensor(columns, device=hidden.device)
                edited[row_index, column_index] = self.interventions[key](hidden[row_index, column_index])
            if isinstance(output, tuple):
                return (edited, *output[1:])
            return edited

        return apply

    def forward(
        self, *args, intervention_prompt_lengths=None, intervention_left_padding=False, **kwargs
    ):
        self._prompt_lengths = intervention_prompt_lengths
        self._left_padded = intervention_left_padding
        # Do not clear this state when forward returns. Gradient checkpointing
        # recomputes transformer layers during backward without re-entering this
        # wrapper; clearing here would make the recomputation omit LoReFT and
        # produce a different autograd graph. The training loop clears it after
        # each backward, and evaluation clears it after consuming the logits.
        return self.base_model(*args, **kwargs)

    def clear_intervention_context(self) -> None:
        self._prompt_lengths = None
        self._left_padded = False

    def generate(self, *args, intervention_prompt_lengths=None, **kwargs):
        """Generate while applying interventions to the left-padded prefill."""
        self._prompt_lengths = intervention_prompt_lengths
        self._left_padded = True
        try:
            return self.base_model.generate(*args, **kwargs)
        finally:
            self._prompt_lengths = None
            self._left_padded = False

    @property
    def device(self):
        return self.base_model.device

    @contextmanager
    def disable_interventions(self):
        previous, self._enabled = self._enabled, False
        try:
            yield
        finally:
            self._enabled = previous

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.interventions.state_dict().items()}

    def save_adapter(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.adapter_state_dict(), directory / "adapter.pt")
        import json

        (directory / "adapter_config.json").write_text(
            json.dumps(asdict(self.loreft_config), indent=2, sort_keys=True), encoding="utf-8"
        )

    def load_adapter(self, directory: Path) -> None:
        state = torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True)
        self.interventions.load_state_dict(state)

    def __del__(self):
        for handle in getattr(self, "_handles", []):
            handle.remove()
