#!/usr/bin/env python
"""Train LoReFT on the harness's conditional target language-model objective.

Example::

    scripts/cluster/launch.sh -j loreft-target_lm -- \
      src/transfer_eval/methods/loreft/train.py --variant target_lm

The base Llama 3.1 model is frozen and loaded with the same 4-bit NF4 settings
as the other trainable methods.  A tied rank-4 LoReFT intervention is learned
at the first and last prompt token in every transformer layer.  Loss is taken
only on authentic target-post completion tokens.  Train and dev are loaded;
test and heldout files are never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
for extra in (REPO_ROOT / "src", REPO_ROOT / "scripts" / "cluster"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import torch  # noqa: E402
from checkpointing import resume_or_start, save_checkpoint  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from transfer_eval.methods.loreft.model import LoreftConfig, LoreftModel  # noqa: E402
from transfer_eval.progress import emit_progress  # noqa: E402

log = logging.getLogger("loreft.train")
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_aspect", "target_lm_trait", "target_lm_trait_full", "target_lm_trait_short")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wrap_prompt(tokenizer, prompt: str) -> str:
    """Wrap the recorded shared prompt as a Llama user turn."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )


def load_records(path: Path, expected_split: str, prompt_template: str) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `transfer-eval build-training`")
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records:
        raise ValueError(f"{path} is empty")
    wrong = sorted({record["split"] for record in records} - {expected_split})
    if wrong:
        raise RuntimeError(f"{path} contains {wrong}, expected only {expected_split!r}")
    from transfer_eval.data.build_training import PLATFORM_LABELS

    invalid = []
    for record in records:
        platform = PLATFORM_LABELS.get(record["platform"], record["platform"].title())
        tail = prompt_template.format(
            room="_", domain="_", topic="_", platform=platform, content_block=""
        ).splitlines()[-1]
        if not record["prompt"].rstrip().endswith(tail.rstrip()):
            invalid.append(record["post_id"])
    if invalid:
        raise RuntimeError(f"{path}: prompt template mismatch at {invalid[0]}")
    records.sort(key=lambda record: record["post_id"])
    return records


def encode(tokenizer, record: dict, max_length: int, prompt_budget: int, *, preserve_prompt: bool = False, completion_budget: int | None = None, budget_source_text: bool = False) -> dict:
    prompt_text = record["prompt"]
    if budget_source_text:
        from transfer_eval.data.build_training import budget_recorded_prompt
        prompt_text = budget_recorded_prompt(tokenizer, prompt_text, prompt_budget)
    from transfer_eval.data.build_training import chat_prompt_ids
    prompt = list(chat_prompt_ids(tokenizer, prompt_text))
    if len(prompt) > prompt_budget and preserve_prompt:
        raise ValueError(f"Full prompt exceeds budget for {record['post_id']}: {len(prompt)} > {prompt_budget}")
    if len(prompt) > prompt_budget:
        prompt = prompt[:48] + prompt[-(prompt_budget - 48) :]
    completion = tokenizer(record["completion"], add_special_tokens=False)["input_ids"]
    completion.append(tokenizer.eos_token_id)
    budget = max_length - len(prompt)
    if completion_budget is not None:
        budget = min(budget, completion_budget)
    if budget < 1:
        raise ValueError("No completion tokens fit after the prompt")
    truncated = len(completion) > budget
    if truncated:
        completion = completion[: max(1, budget)]
        completion[-1] = tokenizer.eos_token_id
    return {
        "input_ids": prompt + completion,
        "labels": [-100] * len(prompt) + completion,
        "n_prompt": len(prompt),
        "n_completion": len(completion),
        "truncated": truncated,
    }


def batch_loss(model, examples, device) -> tuple[torch.Tensor, int]:
    if isinstance(examples, dict):
        examples = [examples]
    width = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), width), model.config.pad_token_id or 0, dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for row, example in enumerate(examples):
        length = len(example["input_ids"])
        ids[row, :length] = torch.tensor(example["input_ids"], device=device)
        labels[row, :length] = torch.tensor(example["labels"], device=device)
        mask[row, :length] = 1
    completion_only = all(e.get("completion_logits_only", False) for e in examples)
    shifted = labels[:, 1:]
    selected = shifted != -100
    base = getattr(model, 'base_model', None)
    head = base.get_output_embeddings() if base is not None else None
    if completion_only and head is not None:
        # Gather the exact row/token pairs before the expensive vocabulary projection.
        # The model still processes the complete sequence with unchanged attention.
        rows, columns = torch.where(selected)
        handle = head.register_forward_pre_hook(lambda _module, inputs: (inputs[0][rows, columns],))
        try:
            output = model(input_ids=ids, attention_mask=mask,
                           intervention_prompt_lengths=[e['n_prompt'] for e in examples])
        finally:
            handle.remove()
        logits = output.logits.float()
        targets = shifted[selected]
    else:
        extra = {}
        if completion_only:
            positions = torch.where(selected.any(dim=0))[0]
            extra['logits_to_keep'] = positions
        output = model(**extra, input_ids=ids, attention_mask=mask,
                       intervention_prompt_lengths=[e['n_prompt'] for e in examples])
        logits = (output.logits if completion_only else output.logits[:, :-1]).float()
        targets = shifted[:, positions] if completion_only else shifted
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1), ignore_index=-100, reduction='sum')
    return loss, sum(e['n_completion'] if 'n_completion' in e else sum(t != -100 for t in e['labels'][1:]) for e in examples)


def calibrate_batches(model, device, args, training_examples=None, validation_examples=None):
    from transfer_eval.methods.loreft.batching import tune_batches
    token = model.config.eos_token_id
    token = token[0] if isinstance(token, list) else token
    def examples(size):
        prompts = [args.prompt_budget, args.prompt_budget // 2, args.prompt_budget // 4, 1]
        result = []
        for i in range(size):
            n = max(1, prompts[i % len(prompts)])
            c = min(args.completion_budget or 256, args.max_length - n)
            result.append(dict(input_ids=[token] * (n + c), labels=[-100] * n + [token] * c,
                               n_prompt=n, n_completion=c, completion_logits_only=args.completion_logits_only))
        return result
    def probe(size, backward):
        model.zero_grad(set_to_none=True)
        try:
            with torch.set_grad_enabled(backward):
                dataset = training_examples if backward else validation_examples
                batch = examples(size) if dataset is None else [dataset[i % len(dataset)] for i in range(size)]
                loss, count = batch_loss(model, batch, device)
                if backward:
                    (loss / count).backward()
        finally:
            model.clear_intervention_context()
            model.zero_grad(set_to_none=True)
    results = {}
    if args.batch_size == 'auto':
        emit_progress('calibrating training batches')
        args.batch_size, results['training'] = tune_batches(lambda n: probe(n, True),
            [n for n in (1, 2, 4, 8) if args.grad_accum % n == 0], device)
    else:
        args.batch_size = int(args.batch_size)
    if args.eval_batch_size == 'auto':
        emit_progress('calibrating validation batches')
        model.eval()
        args.eval_batch_size, results['validation'] = tune_batches(lambda n: probe(n, False),
            [1, 2, 4, 8, 16, 32, 64, 128], device)
        model.train()
    else:
        args.eval_batch_size = int(args.eval_batch_size)
    if args.batch_size < 1 or args.eval_batch_size < 1 or args.grad_accum % args.batch_size:
        raise ValueError('Training batch must divide the effective --grad-accum example count; batch sizes must be positive')
    return results


@torch.no_grad()
def evaluate(model, examples: list[dict], device, phase: str = "validation", batch_size: int = 1) -> dict:
    model.eval()
    total, tokens = 0.0, 0
    emit_progress(phase, 0, len(examples), "posts")
    last_update = time.monotonic()
    for start in range(0, len(examples), batch_size):
        batch = [examples[i] for i in range(start, min(start + batch_size, len(examples)))]
        index = start + len(batch)
        loss, count = batch_loss(model, batch, device)
        total += float(loss)
        tokens += count
        model.clear_intervention_context()
        if time.monotonic() - last_update >= 2 or index == len(examples):
            emit_progress(phase, index, len(examples), "posts")
            last_update = time.monotonic()
    model.train()
    nll = total / max(tokens, 1)
    return {
        "split": "dev",
        "nll": nll,
        "ppl": math.exp(min(nll, 20.0)),
        "n_examples": len(examples),
        "n_tokens": tokens,
    }


def parse_layers(value: str, count: int) -> tuple[int, ...]:
    if value == "all":
        return tuple(range(count))
    layers = tuple(sorted({int(item) for item in value.split(",") if item.strip()}))
    if not layers:
        raise ValueError("--layers must be 'all' or a comma-separated list")
    return layers


def build_model(config: LoreftConfig, four_bit: bool) -> LoreftModel:
    quant = None
    if four_bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        quantization_config=quant,
        device_map={"": 0},
    )
    base.config.use_cache = False
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    # PEFT's ``prepare_model_for_kbit_training`` is intended primarily for
    # training adapters attached to quantized weight modules. LoReFT trains
    # separate residual-stream interventions, so all it needs from that setup
    # is a frozen base and a differentiable checkpointed activation path. Keep
    # those requirements explicit so this method does not depend on PEFT.
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    model = LoreftModel(base, config)
    # Only interventions may receive optimiser updates.
    for parameter in model.interventions.parameters():
        parameter.requires_grad_(True)
    return model


def replace_best(model: LoreftModel, destination: Path, metadata: dict) -> None:
    staging = destination.with_name(destination.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    model.save_adapter(staging)
    (staging / "training_config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    if destination.exists():
        shutil.rmtree(destination)
    os.replace(staging, destination)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="target_lm", choices=VARIANTS)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "training"))
    parser.add_argument("--ckpt-dir", default=os.environ.get("HARNESS_CKPT_DIR", ""))
    parser.add_argument("--layers", default="all")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--first-n", type=int, default=1)
    parser.add_argument("--last-n", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--prompt-budget", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--batch-size", default="1", help="Physical training batch or auto; effective batch remains --grad-accum examples")
    parser.add_argument("--eval-batch-size", default="1", help="Validation batch or auto")
    parser.add_argument("--tokenize-workers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--preserve-prompt", action="store_true")
    parser.add_argument("--budget-source-text", action="store_true", help="Shorten source text to the prompt budget while preserving metadata and attributes")
    parser.add_argument("--completion-budget", type=int)
    parser.add_argument("--completion-logits-only", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data_dir = Path(args.data_dir)
    manifest = data_dir / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} is required to validate the prompt template")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    prompt_template = manifest_data.get("prompt_template")
    if not prompt_template:
        raise ValueError(f"{manifest} does not record prompt_template")
    selection_split = "val"
    selection_split = manifest_data.get("selection", {}).get("source", "val")
    train_path = data_dir / f"{args.variant}.train.jsonl"
    dev_path = data_dir / f"{args.variant}.dev.jsonl"
    emit_progress("reading training data")
    train_records = load_records(train_path, "train", prompt_template)
    emit_progress("reading development data")
    dev_records = load_records(dev_path, selection_split, prompt_template)
    overlap = {r["post_id"] for r in train_records} & {r["post_id"] for r in dev_records}
    if overlap:
        raise RuntimeError(f"{len(overlap)} post IDs occur in both train and dev")
    if args.limit:
        train_records, dev_records = train_records[: args.limit], dev_records[: args.limit]
        log.warning("limited smoke run; these values are not study results")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.tokenize_workers < 1:
        raise ValueError('--tokenize-workers must be positive')
    import transformers

    from transfer_eval.data.token_cache import CachedTokenizer
    from transfer_eval.methods.loreft.encoding import encode_records
    tokenizer = CachedTokenizer(tokenizer)
    options = dict(max_length=args.max_length, prompt_budget=args.prompt_budget,
                   preserve_prompt=args.preserve_prompt, completion_budget=args.completion_budget,
                   budget_source_text=args.budget_source_text)
    token_identity = dict(options=options, base_model=BASE_MODEL, transformers=transformers.__version__,
        vocab_sha256=hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
        chat_template=tokenizer.chat_template, encoder_sha256=sha256_file(Path(__file__)),
        renderer_sha256=sha256_file(REPO_ROOT / 'src/transfer_eval/data/build_training.py'),
        encoding_sha256=sha256_file(REPO_ROOT / 'src/transfer_eval/methods/loreft/encoding.py'),
        token_cache_sha256=sha256_file(REPO_ROOT / 'src/transfer_eval/data/token_cache.py'))
    encoded_dir = data_dir / '.encoded'
    train = encode_records(train_records, tokenizer, options, args.tokenize_workers, encoded_dir,
        dict(token_identity, source_sha256=sha256_file(train_path)), 'tokenizing training data')
    n_train_cells = len({r["cell_id"] for r in train_records})
    del train_records
    dev = encode_records(dev_records, tokenizer, options, args.tokenize_workers, encoded_dir,
        dict(token_identity, source_sha256=sha256_file(dev_path)), 'tokenizing development data')
    del dev_records
    train.completion_logits_only = dev.completion_logits_only = args.completion_logits_only

    # Llama 3.1 8B has 32 layers. Resolve against the loaded config so a changed
    # base cannot silently produce invalid intervention indices.
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(BASE_MODEL)
    loreft_config = LoreftConfig(
        layers=parse_layers(args.layers, model_config.num_hidden_layers),
        rank=args.rank,
        first_n=args.first_n,
        last_n=args.last_n,
        dropout=args.dropout,
    )
    emit_progress("loading model")
    model = build_model(loreft_config, not args.bf16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibration = calibrate_batches(model, device, args, train, dev)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    n_trainable = sum(parameter.numel() for parameter in trainable)
    steps_per_epoch = max(1, math.ceil(len(train) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, total_steps - args.warmup)
        return max(0.0, 1.0 - min(progress, 1.0))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    ckpt_dir = Path(
        args.ckpt_dir or REPO_ROOT / "runs" / "checkpoints" / f"loreft-{args.variant}"
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "history": [],
        "best_nll": float("inf"),
        "best_epoch": -1,
        "epochs_without_improvement": 0,
        "stopped": False,
    }
    run_meta = {
        "method": "loreft",
        "paper": "https://arxiv.org/abs/2404.03592",
        "base_model": BASE_MODEL,
        "variant": args.variant,
        "config": asdict(loreft_config),
        "quantisation": "bf16" if args.bf16 else "nf4-4bit-double",
        "per_device_batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "batch_calibration": calibration,
        "effective_batch_size": args.grad_accum,
        "microbatches_per_step": args.grad_accum // args.batch_size,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "prompt_budget": args.prompt_budget,
        "preserve_prompt": args.preserve_prompt,
        "budget_source_text": args.budget_source_text,
        "completion_budget": args.completion_budget,
        "completion_logits_only": args.completion_logits_only,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "n_train": len(train),
        "n_dev": len(dev),
        "n_train_cells": n_train_cells,
        "trainable_parameters": n_trainable,
        "checkpoint_selection": "lowest development NLL among trained adapters",
        "loss": "sum over completion tokens; prompt masked with -100",
        "intervention_positions": "first/last prompt tokens only; tied within each layer",
        "limit": args.limit or None,
        "input_files": {
            "train": {"path": str(train_path), "sha256": sha256_file(train_path)},
            "dev": {"path": str(dev_path), "sha256": sha256_file(dev_path)},
        },
    }
    (ckpt_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2, sort_keys=True), encoding="utf-8"
    )

    def write_metrics() -> None:
        (ckpt_dir / "metrics.json").write_text(
            json.dumps({"run": run_meta, **state}, indent=2, sort_keys=True), encoding="utf-8"
        )

    def restore(checkpoint) -> None:
        adapter = checkpoint.path / "adapter"
        if adapter.exists():
            model.load_adapter(adapter)
        payload = checkpoint.payload or {}
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        for key in state:
            if key in payload:
                state[key] = payload[key]

    def checkpoint(step: int, note: str) -> None:
        emit_progress("saving checkpoint", optimizer_step=step)
        save_checkpoint(
            ckpt_dir,
            step,
            payload={"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), **state},
            meta={"note": note, "best_nll": state["best_nll"]},
            save_fn=lambda directory: model.save_adapter(directory / "adapter"),
            keep_last=1,
        )
        write_metrics()

    start_step, _ = resume_or_start(ckpt_dir, restore=restore)
    # Older checkpoints used the unmodified model as the selection threshold.
    # Recover their current trained adapter when no trained best was selected.
    if state["best_epoch"] == 0:
        metrics = evaluate(model, dev, device, batch_size=args.eval_batch_size)
        state["best_nll"] = metrics["nll"]
        state["best_epoch"] = max(1, start_step // steps_per_epoch)
        state["epochs_without_improvement"] = 0
        state["stopped"] = False
        replace_best(model, ckpt_dir / "best", {**run_meta,
            "best_epoch": state["best_epoch"], "best_dev_nll": metrics["nll"],
            "history": state["history"], "selection_note": "Recovered current trained adapter from legacy checkpoint"})
        write_metrics()

    model.train()
    step = start_step
    for epoch in range(start_step // steps_per_epoch, args.epochs):
        if state["stopped"]:
            break
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        skip = max(0, step - epoch * steps_per_epoch)
        emit_progress("training epoch", skip, steps_per_epoch, "optimizer steps", epoch=epoch + 1, max_epochs=args.epochs, optimizer_step=step, planned_optimizer_steps=total_steps, eta_scope="current epoch; validation and later epochs excluded; early stopping enabled")
        last_update = time.monotonic()
        epoch_loss, epoch_tokens = 0.0, 0
        for local_step in range(steps_per_epoch):
            batch = order[local_step * args.grad_accum : (local_step + 1) * args.grad_accum]
            if local_step < skip or not batch:
                continue
            optimizer.zero_grad(set_to_none=True)
            step_tokens = sum(train[index]["n_completion"] for index in batch)
            for start in range(0, len(batch), args.batch_size):
                microbatch = [train[index] for index in batch[start:start + args.batch_size]]
                loss, count = batch_loss(model, microbatch, device)
                (loss / max(step_tokens, 1)).backward()
                model.clear_intervention_context()
                epoch_loss += float(loss.detach())
                epoch_tokens += count
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if time.monotonic() - last_update >= 2 or local_step + 1 == steps_per_epoch:
                emit_progress("training epoch", local_step + 1, steps_per_epoch, "optimizer steps", epoch=epoch + 1, max_epochs=args.epochs, optimizer_step=step, planned_optimizer_steps=total_steps)
                last_update = time.monotonic()
            if step % 20 == 0:
                log.info("epoch %d step %d/%d train nll %.4f", epoch + 1, step, total_steps, epoch_loss / max(epoch_tokens, 1))
            if args.save_every and step % args.save_every == 0:
                checkpoint(step, f"epoch {epoch + 1} step {step}")
                emit_progress("training epoch", local_step + 1, steps_per_epoch, "optimizer steps", epoch=epoch + 1, max_epochs=args.epochs, optimizer_step=step, planned_optimizer_steps=total_steps)

        metrics = evaluate(model, dev, device, batch_size=args.eval_batch_size)
        metrics.update(epoch=epoch + 1, step=step, train_nll=epoch_loss / max(epoch_tokens, 1))
        state["history"].append(metrics)
        improved = metrics["nll"] < state["best_nll"] - 1e-4
        if improved:
            state["best_nll"] = metrics["nll"]
            state["best_epoch"] = epoch + 1
            state["epochs_without_improvement"] = 0
            replace_best(model, ckpt_dir / "best", {**run_meta, "best_epoch": epoch + 1, "best_dev_nll": metrics["nll"], "history": state["history"]})
        else:
            state["epochs_without_improvement"] += 1
        state["stopped"] = state["epochs_without_improvement"] >= args.patience
        log.info("epoch %d train nll %.4f dev nll %.4f%s", epoch + 1, metrics["train_nll"], metrics["nll"], " (best)" if improved else "")
        checkpoint(step, f"epoch {epoch + 1} complete")

    write_metrics()
    emit_progress("training finished", step, total_steps, "optimizer steps", early_stopped=state["stopped"], best_epoch=state["best_epoch"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
