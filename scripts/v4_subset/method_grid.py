"""Frozen audience-holdout method grid. Independent workers, atomic outputs, no benchmarks.

Run --execute to launch all methods. Run --status to inspect a detached run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/cluster"))
from run import DATA, PYTHON, environment  # noqa: E402

from transfer_eval.data.v4 import BASE_MODEL, STYLES, VARIANTS  # noqa: E402

METHODS = ("soft_prompt", "lora", "loreft", "steering", "direct_prompt")
CONTROLS = ("identity", "shuffle_control", "target_sample")
METRICS = ("structural", "classifier", "distributional", "semantic", "trm", "degeneracy")
DEFAULT_RUN = ROOT / "runs/method-grid-source-only-20261010"


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_command(method, variant, run):
    dest = run / "checkpoints" / method / variant
    cmd = [
        str(PYTHON),
        "-u",
        str(ROOT / f"src/transfer_eval/methods/{method}/train.py"),
        "--variant",
        variant,
        "--data-dir",
        str(run / "prepared/training"),
        "--ckpt-dir",
        str(dest),
        "--max-length",
        "2320",
        "--grad-accum",
        "8",
        "--seed",
        "17",
    ]
    if method == "soft_prompt":
        return cmd + [
            "--n-virtual-tokens",
            "16",
            "--lr",
            "0.003",
            "--init",
            "sampled_vocab",
            "--epochs",
            "20",
            "--patience",
            "4",
        ]
    if method == "lora":
        return cmd + [
            "--config",
            "all-r16",
            "--epochs",
            "12",
            "--patience",
            "3",
            "--prompt-budget",
            "2048",
        ]
    return cmd + [
        "--epochs",
        "12",
        "--patience",
        "3",
        "--rank",
        "4",
        "--layers",
        "all",
        "--first-n",
        "1",
        "--last-n",
        "1",
        "--lr",
        "0.004",
        "--prompt-budget",
        "2048",
        "--completion-budget",
        "256",
        "--preserve-prompt",
        "--completion-logits-only",
    ]


def prepare(run, source_in_annotation_training=False):
    from source_only_protocol import prepare_source_only

    audit = prepare_source_only(DATA, run, source_in_annotation_training)
    manifest = dict(
        schema="source-only-method-grid-2",
        data_audit=audit,
        corpus_posts=960,
        train_audiences=4,
        test_audiences=2,
        inference_batch=32,
        n_samples=4,
        max_new_tokens=255,
        prompt_budget=2048,
        sequence_budget=2320,
        seed=17,
        metrics=METRICS,
        methods=METHODS,
        variants=VARIANTS,
        styles=STYLES,
        training_commands={
            f"{m}.{v}": training_command(m, v, run) for m in METHODS[:3] for v in VARIANTS
        },
        pairing="Uniform seeded random source in exact source-platform/topic/audience train cell",
        aspects="Every source annotation, no target annotations",
        source_text_in_training=audit["source_text_in_training"],
        annotation_training=(
            "Aspect and Trait train on their annotations plus the paired source text"
            if source_in_annotation_training
            else "Aspect and Trait train on their annotations only"
        ),
        traits="Source profile only; full when complete prompt fits 2048, otherwise all titles/keywords and first two descriptions",
        steering_selection="Minimum dev completion NLL; 8/16/24, alpha 0/.02/.05/.1; same choice for both inference styles",
        direct_prompt_note="Paired aliases base because there is no paired-training objective for direct prompting",
        annotation_note="Supplied profiles; upstream construction split is not independently established",
    )
    write_json(run / "manifest.json", manifest)


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model.eval()
    return model, tok


def fit_steering(model, tok, variant, run):
    import torch

    from transfer_eval.methods.lora.prompting import wrap_prompt
    from transfer_eval.methods.steering.runtime import apply_steering

    sums, counts, norms = {}, {}, []
    rows = read(run / "prepared" / f"steering.{variant}.jsonl")
    with torch.inference_mode():
        for index, row in enumerate(rows):
            assert row["split"] == "train"
            p = tok(wrap_prompt(tok, row["prompt"]), add_special_tokens=False)["input_ids"]
            c = tok(row["completion"], add_special_tokens=False)["input_ids"]
            assert p and c and len(p) + len(c) <= 2304
            ids = torch.tensor([p + c], device=model.device)
            # Decoder only: avoid allocating the vocabulary logits during fitting.
            out = model.model(input_ids=ids, output_hidden_states=True, use_cache=False)
            states = torch.stack(
                [h[0, len(p) :].float().mean(0).cpu() for h in out.hidden_states]
            )
            norm = torch.stack(
                [h[0, len(p) :].float().norm(dim=-1).mean().cpu() for h in out.hidden_states]
            )
            pf = row["platform"].lower()
            sums[pf] = sums.get(pf, 0) + states
            counts[pf] = counts.get(pf, 0) + 1
            norms.append(norm)
            if index % 100 == 0:
                print(f"steering fit {index}/{len(rows)}", flush=True)
    vector = sums["reddit"] / counts["reddit"] - sums["linkedin"] / counts["linkedin"]
    norm = torch.stack(norms).mean(0)
    dest = run / "checkpoints/steering" / variant
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            base_model=BASE_MODEL, variant=variant, vector=vector, act_norm=norm, counts=counts
        ),
        dest / "vectors.pt",
    )
    dev = read(run / "prepared/training" / f"{variant}.dev.jsonl")
    encoded = []
    for row in dev:
        assert row["split"] == "val"
        p = tok(wrap_prompt(tok, row["prompt"]), add_special_tokens=False)["input_ids"]
        c = tok(row["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        encoded.append((p, c))
    scores = []
    for layer, alpha in [(16, 0.0)] + [
        (layer_id, a) for layer_id in (8, 16, 24) for a in (0.02, 0.05, 0.1)
    ]:
        delta = alpha * vector[layer] / vector[layer].norm().clamp_min(1e-9) * norm[layer]
        total = 0.0
        tokens = 0
        with apply_steering(model, {layer: delta}), torch.inference_mode():
            for p, c in encoded:
                ids = torch.tensor([p + c], device=model.device)
                labels = ids.clone()
                labels[:, : len(p)] = -100
                loss = model(input_ids=ids, labels=labels, use_cache=False).loss
                total += float(loss) * len(c)
                tokens += len(c)
        scores.append(dict(layer=layer, alpha=alpha, dev_nll=total / tokens))
        print("steering selection", scores[-1], flush=True)
    best = min(scores, key=lambda x: (x["dev_nll"], x["alpha"], x["layer"]))
    write_json(
        dest / "selection.json",
        dict(best=best, grid=scores, selection_split="val", test_used=False),
    )
    return {
        best["layer"]: best["alpha"]
        * vector[best["layer"]]
        / vector[best["layer"]].norm().clamp_min(1e-9)
        * norm[best["layer"]]
    }


def strip_completion(out, enc, soft=False):
    import torch

    n = enc["input_ids"].shape[1]
    echoed = out.shape[1] >= n and bool(torch.equal(out[:, :n], enc["input_ids"]))
    if not soft and not echoed:
        raise RuntimeError("Generation did not return the expected input prefix")
    return out[:, n:] if echoed else out


def validate_outputs(rows, tasks):
    expected = {(t.task_id, k) for t in tasks for k in range(4)}
    actual = [(r["task_id"], r["meta"]["sample_index"]) for r in rows]
    assert len(actual) == len(expected) and set(actual) == expected, (
        "Missing/duplicate task draws"
    )


def generate(model, tok, method, variant, run, deltas=None):
    import torch
    from source_only_protocol import SourceOnlyConditioner

    from transfer_eval.data.schema import TransferTask
    from transfer_eval.methods.lora.prompting import wrap_prompt
    from transfer_eval.methods.steering.runtime import apply_steering
    from transfer_eval.transfer.lora import _draw_seed

    tasks = [TransferTask(**row) for row in read(DATA / "evaluation/tasks.test.jsonl")]
    for style in STYLES:
        name = f"{method}_{variant}_{style}"
        conditioner = SourceOnlyConditioner(run, variant, style)
        prompts = [wrap_prompt(tok, conditioner.render(t)) for t in tasks]
        lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        assert max(lengths) <= 2048
        jobs = sorted(
            [(i, k) for i in range(len(tasks)) for k in range(4)],
            key=lambda j: (lengths[j[0]], j),
        )
        results = {}

        def batch(chunk, prompts=prompts, results=results):
            seed = _draw_seed(17, tasks[chunk[0][0]].task_id, chunk[0][1])
            enc = tok(
                [prompts[i] for i, k in chunk],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            torch.manual_seed(seed)
            extra = (
                {"intervention_prompt_lengths": enc["attention_mask"].sum(1).tolist()}
                if method == "loreft"
                else {}
            )
            with (
                torch.inference_mode(),
                apply_steering(model, deltas) if deltas else nullcontext(),
            ):
                out = model.generate(
                    **enc,
                    **extra,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    max_new_tokens=255,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )
            completions = strip_completion(out, enc, soft=method == "soft_prompt")
            texts = [tok.decode(row, skip_special_tokens=True).strip() for row in completions]
            assert len(texts) == len(chunk)
            for job, text in zip(chunk, texts, strict=True):
                results[job] = (text, seed, None if text else "empty_generation", len(chunk))

        def robust(chunk, results=results):
            try:
                batch(chunk)
            except Exception as exc:
                torch.cuda.empty_cache()
                if len(chunk) > 1:
                    middle = len(chunk) // 2
                    robust(chunk[:middle])
                    robust(chunk[middle:])
                else:
                    results[chunk[0]] = ("", None, f"{type(exc).__name__}: {exc}", 1)

        for offset in range(0, len(jobs), 32):
            robust(jobs[offset : offset + 32])
            print(f"{name} {min(offset + 32, len(jobs))}/{len(jobs)}", flush=True)
        rows = []
        for i, t in enumerate(tasks):
            for k in range(4):
                text, seed, error, batch_size = results[(i, k)]
                rows.append(
                    dict(
                        task_id=t.task_id,
                        cell_id=t.cell_id,
                        transfer_fn=name,
                        output_text=text,
                        meta=dict(
                            sample_index=k,
                            seed=seed,
                            ok=error is None,
                            error=error,
                            batch_size=batch_size,
                            **conditioner.task_metadata(t),
                        ),
                    )
                )
        validate_outputs(rows, tasks)
        write_rows(run / "evaluation" / f"outputs.{name}.test.jsonl", rows)
        write_json(
            run / "evaluation" / f"transfer_fn.{name}.json",
            dict(
                name=name,
                method=method,
                variant=variant,
                base_model=BASE_MODEL,
                quantisation="nf4-4bit-double",
                batch_size=32,
                n_samples=4,
                max_new_tokens=255,
                temperature=1.0,
                top_p=0.95,
                inference_conditioning=conditioner.describe(),
            ),
        )


def worker(method, variant, run):
    import torch

    if method in METHODS[:3]:
        subprocess.run(training_command(method, variant, run), check=True, cwd=ROOT)
    model, tok = load_base()
    deltas = None
    adapter = run / "checkpoints" / method / variant / "best"
    if method in ["lora", "soft_prompt"]:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter)).eval()
    elif method == "loreft":
        from transfer_eval.methods.loreft.model import LoreftConfig, LoreftModel

        cfg = json.loads((adapter / "adapter_config.json").read_text())
        cfg["layers"] = tuple(cfg["layers"])
        model = LoreftModel(model, LoreftConfig(**cfg))
        model.load_adapter(adapter)
        model.eval()
    elif method == "steering":
        deltas = fit_steering(model, tok, variant, run)
    generate(model, tok, method, variant, run, deltas)
    torch.cuda.empty_cache()


def finish(run, scored):
    """Write controls and score every column in ``scored`` (method, variant) jobs."""
    scored = set(scored)
    paired_alias = ("direct_prompt", "target_lm") in scored and any(
        v == "target_lm_paired" for _, v in scored
    )
    from transfer_eval.data.schema import PostRecord, TransferTask
    from transfer_eval.transfer.base import Corpus, build_transfer_fn

    tasks = [TransferTask(**r) for r in read(DATA / "evaluation/tasks.test.jsonl")]
    corpus = Corpus(
        [
            PostRecord(**r)
            for split in ["train", "val", "test"]
            for r in read(DATA / "evaluation" / f"posts.{split}.jsonl")
        ]
    )
    for name in CONTROLS:
        fn = build_transfer_fn(name, n_samples=4)
        rows = [o.model_dump() for o in fn.run(tasks, corpus)]
        # Identity uses one output per task in its implementation; replicate the
        # deterministic control to match requested draw inventory explicitly.
        if name == "identity":
            rows = [
                {**r, "meta": {**r["meta"], "sample_index": k}} for r in rows for k in range(4)
            ]
        validate_outputs(rows, tasks)
        write_rows(run / "evaluation" / f"outputs.{name}.test.jsonl", rows)
        write_json(run / "evaluation" / f"transfer_fn.{name}.json", fn.describe())
    for style in STYLES if paired_alias else ():
        original = f"direct_prompt_target_lm_{style}"
        alias = f"direct_prompt_target_lm_paired_{style}"
        rows = read(run / "evaluation" / f"outputs.{original}.test.jsonl")
        for row in rows:
            row["transfer_fn"] = alias
            row["meta"].update(
                training_variant="target_lm_paired", identical_prompt_alias_of=original
            )
        write_rows(run / "evaluation" / f"outputs.{alias}.test.jsonl", rows)
        write_json(
            run / "evaluation" / f"transfer_fn.{alias}.json",
            dict(name=alias, identical_prompt_alias_of=original),
        )
    names = [
        f"{m}_{v}_{s}"
        for m in METHODS
        for v in VARIANTS
        for s in STYLES
        if (m, v) in scored or (paired_alias and (m, v) == ("direct_prompt", "target_lm_paired"))
    ] + list(CONTROLS)
    for name in names:
        validate_outputs(read(run / "evaluation" / f"outputs.{name}.test.jsonl"), tasks)
    cmd = [
        str(PYTHON),
        "-u",
        "-m",
        "transfer_eval.cli",
        "--data-dir",
        str(DATA / "evaluation"),
        "--run-dir",
        str(run / "evaluation"),
        "evaluate",
        "--split",
        "test",
        "--fn",
        *names,
        "--metrics",
        *METRICS,
        "--embedding-backend",
        "sentence-transformers",
        "--embedding-model",
        "google/embeddinggemma-300m",
        "--embedding-dim",
        "512",
        "--bootstrap-unit",
        "cell",
    ]
    with (run / "logs/evaluate.log").open("w") as log:
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def all_jobs():
    return [
        (m, v)
        for m in METHODS
        for v in VARIANTS
        if not (m == "direct_prompt" and v == "target_lm_paired")
    ]


def job_inputs(run, method, variant):
    """Prepared files a job's outputs depend on; reuse requires them unchanged."""
    files = ["prepared/inference.json"]
    if method in METHODS[:3]:
        files += [f"prepared/training/{variant}.{part}.jsonl" for part in ("train", "dev")]
    elif method == "steering":
        files += [f"prepared/steering.{variant}.jsonl",
                  f"prepared/training/{variant}.dev.jsonl"]
    return {f: sha(run / f) for f in files}


def reuse_outputs(run, source, jobs):
    """Copy outputs of jobs not rerun, refusing any whose inputs changed."""
    import shutil

    reused = {}
    for method, variant in jobs:
        key = f"{method}.{variant}"
        mine, theirs = job_inputs(run, method, variant), job_inputs(source, method, variant)
        if mine != theirs:
            changed = sorted(f for f in mine if mine[f] != theirs[f])
            raise RuntimeError(f"Cannot reuse {key}: inputs differ ({', '.join(changed)})")
        for style in STYLES:
            name = f"{method}_{variant}_{style}"
            for kind in ("outputs", "transfer_fn"):
                suffix = "test.jsonl" if kind == "outputs" else "json"
                src = source / "evaluation" / f"{kind}.{name}.{suffix}"
                dst = run / "evaluation" / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                reused[str(dst.relative_to(run))] = sha(dst)
    write_json(run / "reused.json", dict(source=str(source), inputs_verified=True, files=reused))
    return reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", choices=METHODS)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--gpus", type=int, default=8, help="Number of GPUs (CUDA indices 0..N-1)")
    parser.add_argument("--jobs-per-gpu", type=int, default=1,
                        help="Concurrent jobs sharing each GPU; scheduling only, outputs unchanged")
    parser.add_argument("--source-in-annotation-training", action="store_true",
                        help="Aspect and Trait also train on the paired source text")
    parser.add_argument("--jobs", nargs="+", metavar="METHOD.VARIANT",
                        help="Run only these jobs; with --reuse-from all others are copied "
                             "from it, otherwise only these jobs are scored")
    parser.add_argument("--reuse-from", type=Path,
                        help="Completed run whose outputs are reused for jobs not rerun")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.status:
        print(
            (run / "status.json").read_text()
            if (run / "status.json").exists()
            else "Not launched"
        )
        return
    if args.worker:
        worker(args.worker, args.variant, run)
        return
    if not (args.execute or args.prepare_only):
        print(
            "12 trained adapters, 4 steering fits, 6 distinct direct-prompt conditions, 3 controls; "
            "--gpus GPUs (default 8), batch 32. Use --execute."
        )
        return
    known = {f"{m}.{v}" for m, v in all_jobs()}
    if args.jobs:
        unknown = sorted(set(args.jobs) - known)
        if unknown:
            raise SystemExit(f"Unknown jobs: {unknown}; choose from {sorted(known)}")
    if args.reuse_from and not (args.reuse_from / "status.json").exists():
        raise SystemExit(f"{args.reuse_from} is not a completed method-grid run")
    if run.exists():
        raise FileExistsError(f"Refusing to overwrite {run}")
    run.mkdir(parents=True)
    (run / "logs").mkdir()
    prepare(run, args.source_in_annotation_training)
    selected = set(args.jobs) if args.jobs else known
    jobs = [(m, v) for m, v in all_jobs() if f"{m}.{v}" in selected]
    if args.reuse_from:
        reuse_outputs(run, args.reuse_from.resolve(),
                      [(m, v) for m, v in all_jobs() if f"{m}.{v}" not in selected])
    if args.prepare_only:
        print(f"Prepared {run}")
        return
    import queue
    import threading

    q = queue.Queue()
    for job in jobs:
        q.put(job)
    status = dict(
        state="running",
        pid=os.getpid(),
        started_at=time.time(),
        gpus=args.gpus,
        jobs_per_gpu=args.jobs_per_gpu,
        jobs={f"{m}.{v}": dict(state="queued") for m, v in jobs},
    )
    lock = threading.Lock()

    def mark(key, **fields):
        with lock:
            status["jobs"][key].update(fields)
            write_json(run / "status.json", status)

    write_json(run / "status.json", status)

    def gpu_worker(slot):
        gpu = slot % args.gpus
        env = environment(gpu, DATA)
        for key in ["VECTORIAL_V4_SOURCE_CONTEXT", "VECTORIAL_V4_STYLE"]:
            env.pop(key, None)
        env["OPENBLAS_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        while True:
            try:
                method, variant = q.get_nowait()
            except queue.Empty:
                return
            key = f"{method}.{variant}"
            mark(key, state="running", gpu=gpu, slot=slot, started_at=time.time())
            with (run / "logs" / f"{key}.log").open("w") as log:
                result = subprocess.run(
                    [
                        str(PYTHON),
                        "-u",
                        str(Path(__file__).resolve()),
                        "--worker",
                        method,
                        "--variant",
                        variant,
                        "--run-dir",
                        str(run),
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            mark(
                key,
                state="complete" if result.returncode == 0 else "failed",
                returncode=result.returncode,
                ended_at=time.time(),
            )

    slots = args.gpus * args.jobs_per_gpu
    with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(gpu_worker, range(slots)))
    if any(j["state"] != "complete" for j in status["jobs"].values()):
        status["state"] = "failed"
        write_json(run / "status.json", status)
        raise RuntimeError("One or more arms failed; see status.json")
    status["state"] = "evaluating"
    write_json(run / "status.json", status)
    try:
        finish(run, all_jobs() if args.reuse_from else jobs)
    except Exception:
        status["state"] = "evaluation_failed"
        write_json(run / "status.json", status)
        raise
    status.update(state="complete", ended_at=time.time())
    write_json(run / "status.json", status)


if __name__ == "__main__":
    main()
