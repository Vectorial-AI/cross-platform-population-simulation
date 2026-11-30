"""Run the frozen V4 study across four independent GPUs.

The first LoReFT adapter can be reused from a completed earlier training job.
Every condition writes to a new run directory. Default mode prints the plan.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

from run import DATA, ROOT, environment, plan

DEFAULT_RUN = ROOT / "runs/v4-subset-study-parallel"
OLD_ADAPTER = ROOT / "runs/v4-subset-study/checkpoints/target_lm/best"
GPUS = {"target_lm": 3, "target_lm_paired": 4, "target_lm_aspect": 5, "target_lm_trait": 7}
ARM_STAGES = {
    "target_lm": (1, 2),
    "target_lm_paired": (3, 4, 5),
    "target_lm_aspect": (6, 7, 8),
    "target_lm_trait": (9, 10, 11),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_reused_adapter(path):
    for name in ("adapter.pt", "adapter_config.json", "training_config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    config = json.loads((path / "training_config.json").read_text())
    if config["variant"] != "target_lm" or config["quantisation"] != "nf4-4bit-double":
        raise ValueError("Reused adapter has the wrong method or quantization")
    for split in ("train", "dev"):
        recorded = config["input_files"][split]["sha256"]
        actual = digest(DATA / "training" / f"target_lm.{split}.jsonl")
        if recorded != actual:
            raise ValueError(f"Reused adapter was trained on different {split} data")
    return {
        "path": str(path),
        "files": {
            name: digest(path / name)
            for name in ("adapter.pt", "adapter_config.json", "training_config.json")
        },
        "best_epoch": config["best_epoch"],
        "best_dev_nll": config["best_dev_nll"],
    }


def output_complete(run, variant, style):
    path = run / "evaluation" / f"outputs.loreft_{variant}_{style}.test.jsonl"
    if not path.exists():
        return False
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, ValueError):
        return False
    tasks = {}
    for row in rows:
        tasks.setdefault(row["task_id"], set()).add(row["meta"].get("sample_index"))
    return (
        len(rows) == 384 and len(tasks) == 96 and all(v == {0, 1, 2, 3} for v in tasks.values())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--inference-batch", type=int, default=1)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.inference_batch < 1:
        parser.error("--inference-batch must be positive")
    from audit import audit

    audit(DATA)
    reused = verify_reused_adapter(OLD_ADAPTER)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run}")
    jobs = plan(DATA.resolve(), run)
    for i in ARM_STAGES["target_lm"]:
        jobs[i]["adapter"] = str(OLD_ADAPTER)
    print(f"Reuse target_lm checkpoint from {OLD_ADAPTER}", flush=True)
    for variant, gpu in GPUS.items():
        print(
            f"GPU {gpu}: {variant} -> "
            + ", ".join(jobs[i]["stage"] for i in ARM_STAGES[variant]),
            flush=True,
        )
    print(
        f"Inference batch: {args.inference_batch}; generation settings and task count unchanged",
        flush=True,
    )
    if not args.execute:
        print("Dry run only", flush=True)
        return
    run.mkdir(parents=True)
    (run / "logs").mkdir()
    (run / "plan.json").write_text(json.dumps(jobs, indent=2) + "\n")
    (run / "parallel_manifest.json").write_text(
        json.dumps(
            dict(gpus=GPUS, inference_batch=args.inference_batch, reused_adapter=reused),
            indent=2,
        )
        + "\n"
    )
    status = {"stages": {"0": "reused"}, "error": None}
    mutex = threading.Lock()

    def mark(index, value):
        with mutex:
            status["stages"][str(index)] = value
            temp = run / "parallel_status.tmp"
            temp.write_text(json.dumps(status, indent=2) + "\n")
            os.replace(temp, run / "parallel_status.json")

    def call(index, gpu):
        job = jobs[index]
        env = environment(gpu, DATA.resolve())
        env["HARNESS_LORA_BATCH"] = str(args.inference_batch)
        if job["stage"] == "generate":
            adapter = Path(job["adapter"])
            if not (adapter / "adapter.pt").is_file():
                raise RuntimeError(f"No selected adapter for {job['variant']}: {adapter}")
            env.update(HARNESS_LOREFT_ADAPTER=str(adapter), VECTORIAL_V4_STYLE=job["style"])
        mark(index, "running")
        try:
            with (run / "logs" / f"{index:02d}-{job['stage']}.log").open("x") as log:
                subprocess.run(
                    job["command"],
                    env=env,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            if job["stage"] == "generate" and not output_complete(
                run, job["variant"], job["style"]
            ):
                raise RuntimeError(f"Stage {index} output lacks the expected 384 draws")
        except Exception:
            mark(index, "failed")
            raise
        mark(index, "complete")
        print(
            f"Completed {index}: {job['stage']} {job.get('variant', '')} {job.get('style', '')}",
            flush=True,
        )

    def arm(variant):
        for index in ARM_STAGES[variant]:
            call(index, GPUS[variant])

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {v: pool.submit(arm, v) for v in GPUS}
            for future in futures.values():
                future.result()
        for index in (12, 13, 14):
            call(index, 3)
    except Exception as exc:
        with mutex:
            status["error"] = f"{type(exc).__name__}: {exc}"
            (run / "parallel_status.json").write_text(json.dumps(status, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
