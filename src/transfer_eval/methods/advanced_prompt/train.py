#!/usr/bin/env python
"""Train Residual Prompt Tuning, DePT, or ADePT on the target LM data.

All three methods freeze the same 4-bit Llama base model and use the same
completion-only conditional language-model objective as vanilla soft prompt
tuning. Test and heldout files are never opened. Run this script separately for
every method and every training variant.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from transfer_eval.methods.advanced_prompt.model import (
    METHODS,
    AdvancedPromptConfig,
    AdvancedPromptModel,
    PromptAdapter,
)
from transfer_eval.methods.soft_prompt.prompting import prompt_tail
from transfer_eval.methods.soft_prompt.train import (
    BASE_MODEL,
    VARIANTS,
    assert_train_only,
    encode_example,
    epoch_order,
    init_text,
    load_split,
)

log = logging.getLogger("advanced_prompt.train")


@dataclass
class Config:
    method: str = "residual_prompt"
    variant: str = "target_lm_paired"
    n_virtual_tokens: int = 16
    rank: int = 8
    offset_alpha: float = 8.0
    residual_bottleneck: int = 64
    prompt_lr: float = 1e-2
    auxiliary_lr: float = 1e-3
    init: str = "text"
    epochs: int = 20
    grad_accum: int = 8
    max_length: int = 768
    min_completion_tokens: int = 256
    warmup_frac: float = 0.1
    weight_decay: float = 0.0
    seed: int = 0
    patience: int = 4
    save_every: int = 50
    data_dir: str = "data/training"
    base_model: str = BASE_MODEL
    load_in_4bit: bool = True
    target_platform: str = "reddit"


def _model_device(model: AdvancedPromptModel):
    return model.device


def _initialise_prompt(adapter, base, tokenizer, cfg: Config) -> None:
    """Match vanilla prompt tuning's text or sampled-vocabulary starts."""
    import torch

    embedding = base.get_input_embeddings()
    if cfg.init == "text":
        ids = tokenizer(
            init_text(cfg.target_platform), add_special_tokens=False
        )["input_ids"]
        if not ids:
            raise ValueError("text initialisation produced no tokens")
        repeats = math.ceil(cfg.n_virtual_tokens / len(ids))
        ids = (ids * repeats)[: cfg.n_virtual_tokens]
    elif cfg.init == "sampled_vocab":
        generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        ids = torch.randint(
            0, min(5000, embedding.weight.shape[0]),
            (cfg.n_virtual_tokens,), generator=generator,
        ).tolist()
    elif cfg.init == "random":
        return
    else:  # defended by argparse too; useful to direct callers
        raise ValueError(f"unknown prompt initialisation {cfg.init!r}")
    with torch.no_grad():
        values = embedding(torch.tensor(ids, device=embedding.weight.device)).float()
        adapter.prompt.copy_(values.to(adapter.prompt.device))


def build_model(cfg: Config):
    """Load one frozen base and attach the selected prompt parameterisation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {
        "device_map": {"": 0} if torch.cuda.is_available() else None,
        "dtype": torch.bfloat16,
    }
    if cfg.load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit training requires CUDA; pass --no-4bit for a CPU smoke test")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    try:
        base = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    except TypeError:  # transformers < 5
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        base = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    try:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:  # older transformers
        base.gradient_checkpointing_enable()
    base.config.use_cache = False

    adapter_cfg = AdvancedPromptConfig(
        method=cfg.method,
        hidden_size=base.config.hidden_size,
        n_virtual_tokens=cfg.n_virtual_tokens,
        rank=cfg.rank,
        max_positions=cfg.max_length,
        offset_alpha=cfg.offset_alpha,
        residual_bottleneck=cfg.residual_bottleneck,
    )
    adapter = PromptAdapter(adapter_cfg).to(base.device)
    _initialise_prompt(adapter, base, tokenizer, cfg)
    model = AdvancedPromptModel(base, adapter)
    n_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    log.info("%s trainable parameters: %d", cfg.method, n_trainable)
    return model, tokenizer


def evaluate(model, tokenizer, records: list[dict], cfg: Config) -> dict:
    """Token-weighted completion NLL on the dev split."""
    import torch

    model.eval()
    total_nll, total_tokens, per_example = 0.0, 0, []
    with torch.no_grad():
        for record in records:
            batch = encode_example(tokenizer, record, cfg)
            n_tokens = batch.pop("n_completion_tokens")
            batch.pop("truncated_prompt")
            batch = {key: value.to(_model_device(model)) for key, value in batch.items()}
            loss = model(**batch).loss
            if not math.isfinite(float(loss)):
                continue
            total_nll += float(loss) * n_tokens
            total_tokens += n_tokens
            per_example.append(float(loss))
    model.train()
    if total_tokens == 0:
        return {"loss": float("nan"), "loss_per_example": float("nan"), "n": 0}
    return {
        "loss": total_nll / total_tokens,
        "loss_per_example": sum(per_example) / len(per_example),
        "n": len(per_example),
        "n_tokens": total_tokens,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="target_lm_paired")
    parser.add_argument("--n-virtual-tokens", type=int, default=16)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--offset-alpha", type=float, default=8.0)
    parser.add_argument("--residual-bottleneck", type=int, default=64)
    parser.add_argument("--prompt-lr", type=float, default=1e-2)
    parser.add_argument("--auxiliary-lr", type=float, default=1e-3)
    parser.add_argument("--init", choices=("text", "sampled_vocab", "random"), default="text")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--data-dir", default="data/training")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--ckpt-dir", default=os.environ.get("HARNESS_CKPT_DIR", ""))
    parser.add_argument("--limit", type=int, default=0, help="smoke runs only")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = Config(
        method=args.method,
        variant=args.variant,
        n_virtual_tokens=args.n_virtual_tokens,
        rank=args.rank,
        offset_alpha=args.offset_alpha,
        residual_bottleneck=args.residual_bottleneck,
        prompt_lr=args.prompt_lr,
        auxiliary_lr=args.auxiliary_lr,
        init=args.init,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        seed=args.seed,
        patience=args.patience,
        save_every=args.save_every,
        data_dir=args.data_dir,
        base_model=args.base_model,
        load_in_4bit=not args.no_4bit,
    )
    if cfg.max_length < 2 or cfg.grad_accum < 1 or cfg.epochs < 1 or cfg.patience < 1:
        raise ValueError("max_length, grad_accum, epochs, and patience must be positive")

    import torch
    from checkpointing import resume_or_start, save_checkpoint
    from transformers import get_cosine_schedule_with_warmup

    data_dir = Path(cfg.data_dir)
    train = load_split(data_dir, cfg.variant, "train")
    assert_train_only(train, f"{data_dir}/{cfg.variant}.train.jsonl")
    dev = load_split(data_dir, cfg.variant, "dev")
    cfg.target_platform = train[0]["platform"]
    if any(record["platform"] != cfg.target_platform for record in dev):
        raise ValueError("train and dev files do not share one target platform")
    if args.limit:
        train, dev = train[: args.limit], dev[: max(2, args.limit // 4)]

    ckpt_dir = Path(
        args.ckpt_dir or f"runs/checkpoints/{cfg.method}_{cfg.variant}"
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    model, tokenizer = build_model(cfg)
    prompt_params, auxiliary_params = model.adapter.training_parameter_groups()
    groups = [{"params": prompt_params, "lr": cfg.prompt_lr}]
    if auxiliary_params:
        groups.append({"params": auxiliary_params, "lr": cfg.auxiliary_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train) / cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(cfg.warmup_frac * total_steps), total_steps
    )
    state = {
        "history": [],
        "best_dev": float("inf"),
        "best_epoch": -1,
        "optimizer_step": 0,
        "epochs_without_improvement": 0,
        "stopped_early": False,
        "finished": False,
    }

    def restore(checkpoint) -> None:
        payload = checkpoint.payload
        model.adapter.load_state_dict(payload["adapter"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        state.update(payload["state"])

    start_step, _ = resume_or_start(ckpt_dir, restore=restore)
    micro_total = len(train) * cfg.epochs
    log.info(
        "method=%s variant=%s train=%d dev=%d start=%d/%d config=%s",
        cfg.method, cfg.variant, len(train), len(dev), start_step, micro_total, asdict(cfg),
    )

    def save_training_checkpoint(step: int, meta: dict) -> None:
        save_checkpoint(
            ckpt_dir,
            step,
            payload={
                "adapter": {
                    key: value.detach().cpu()
                    for key, value in model.adapter.state_dict().items()
                },
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
                "config": asdict(cfg),
            },
            meta=meta,
            keep_last=2,
        )

    def save_best() -> None:
        best, staging = ckpt_dir / "best", ckpt_dir / "best.tmp"
        if staging.exists():
            shutil.rmtree(staging)
        model.adapter.save_adapter(staging, inference_only=True)
        (staging / "training_config.json").write_text(
            json.dumps(
                {
                    **asdict(cfg),
                    "dev_loss": state["best_dev"],
                    "best_epoch": state["best_epoch"],
                    "trainable_parameters": sum(p.numel() for p in model.adapter.parameters()),
                    "inference_parameters": sum(
                        tensor.numel() for tensor in model.adapter.inference_state_dict().values()
                    ),
                    "context_offset_policy": "conditioning tokens only",
                    "prompt_template_tail": prompt_tail(cfg.target_platform),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        if best.exists():
            shutil.rmtree(best)
        os.replace(staging, best)

    def write_summary() -> None:
        (ckpt_dir / "summary.json").write_text(
            json.dumps(
                {
                    "config": asdict(cfg),
                    "n_train": len(train),
                    "n_dev": len(dev),
                    "n_cells_train": len({record["cell_id"] for record in train}),
                    "steps_per_epoch": steps_per_epoch,
                    "history": state["history"],
                    "best_dev_loss": state["best_dev"],
                    "best_epoch": state["best_epoch"],
                    "stopped_early": state["stopped_early"],
                    "finished": state["finished"],
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    if start_step > 0 and (
        state.get("stopped_early")
        or state.get("epochs_without_improvement", 0) >= cfg.patience
        or state.get("finished")
    ):
        log.info("run is already complete; nothing to resume")
        return 0

    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.time()
    if start_step == 0:
        initial = evaluate(model, tokenizer, dev, cfg)
        state["history"].append({"epoch": -1, "micro_step": 0, "dev": initial})
        state["best_dev"] = initial["loss"]
        save_best()
        write_summary()
        log.info("initialisation dev loss %.4f", initial["loss"])

    step = start_step
    while step < micro_total:
        epoch = step // len(train)
        order = epoch_order(len(train), epoch, cfg.seed)
        within = step % len(train)
        running, running_n = 0.0, 0
        for index in range(within, len(train)):
            batch = encode_example(tokenizer, train[order[index]], cfg)
            batch.pop("n_completion_tokens")
            batch.pop("truncated_prompt")
            batch = {key: value.to(_model_device(model)) for key, value in batch.items()}
            loss = model(**batch).loss
            (loss / cfg.grad_accum).backward()
            running += float(loss.detach())
            running_n += 1
            step += 1
            at_boundary = (step % cfg.grad_accum == 0) or (step % len(train) == 0)
            if at_boundary:
                torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                state["optimizer_step"] += 1
                opt_step = state["optimizer_step"]
                if opt_step % 10 == 0:
                    log.info(
                        "epoch %d micro %d/%d train loss %.4f lr=%s",
                        epoch, step, micro_total, running / max(1, running_n),
                        [f"{lr:.2e}" for lr in scheduler.get_last_lr()],
                    )
                    running, running_n = 0.0, 0
                if opt_step % cfg.save_every == 0 and step % len(train) != 0:
                    save_training_checkpoint(step, {"epoch": epoch, "kind": "interval"})

        dev_metrics = evaluate(model, tokenizer, dev, cfg)
        state["history"].append(
            {
                "epoch": epoch,
                "micro_step": step,
                "dev": dev_metrics,
                "seconds": round(time.time() - started, 1),
            }
        )
        improved = dev_metrics["loss"] < state["best_dev"] - 1e-4
        if improved:
            state["best_dev"] = dev_metrics["loss"]
            state["best_epoch"] = epoch
            state["epochs_without_improvement"] = 0
            save_best()
        else:
            state["epochs_without_improvement"] += 1
        if state["epochs_without_improvement"] >= cfg.patience:
            state["stopped_early"] = True
        save_training_checkpoint(
            step, {"epoch": epoch, "kind": "epoch", "dev_loss": dev_metrics["loss"]}
        )
        write_summary()
        log.info("epoch %d dev loss %.4f%s", epoch, dev_metrics["loss"], " (best)" if improved else "")
        if state["stopped_early"]:
            break

    state["finished"] = True
    write_summary()
    log.info("done: best dev loss %.4f at epoch %d", state["best_dev"], state["best_epoch"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
