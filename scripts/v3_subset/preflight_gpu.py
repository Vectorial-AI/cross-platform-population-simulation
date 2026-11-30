"""One diagnostic forward/backward pass at the study ceiling; no optimizer update."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from transfer_eval.methods.loreft.model import LoreftConfig
from transfer_eval.methods.loreft.train import BASE_MODEL, batch_loss, build_model

root = Path(__file__).resolve().parents[2]
assert torch.cuda.is_available()
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
model = build_model(LoreftConfig(layers=tuple(range(32)), rank=4, first_n=1, last_n=1), True)
model.train()
# Exercise the full configured ceiling, including 513 scored completion tokens.
example = {
    "input_ids": [tokenizer.bos_token_id] + [9906] * 8190 + [tokenizer.eos_token_id],
    "labels": [-100] * 7679 + [9906] * 512 + [tokenizer.eos_token_id],
    "n_prompt": 7679,
    "n_completion": 513,
    "completion_logits_only": True,
}
torch.cuda.reset_peak_memory_stats()
loss, count = batch_loss(model, example, torch.device("cuda"))
(loss / count).backward()
model.clear_intervention_context()
assert torch.isfinite(loss)
assert any(
    p.grad is not None and torch.isfinite(p.grad).all()
    for p in model.interventions.parameters()
)
result = {
    "device": torch.cuda.get_device_name(0),
    "sequence_tokens": 8192,
    "completion_tokens": count,
    "quantization": "NF4 double, bf16 compute",
    "batch_size": 1,
    "optimizer_updates": 0,
    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    "torch": torch.__version__,
    "nll": float(loss.detach()) / count,
}
path = root / "runs/v3-subset-study/preflight_gpu.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
