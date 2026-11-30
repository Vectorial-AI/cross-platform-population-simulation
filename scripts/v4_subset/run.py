"""Print the V4 plan by default. Execution requires an explicit --execute."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from transfer_eval.data.v4 import STYLES, VARIANTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_v4/subset_study"
RUN = ROOT / "runs/v4-subset-study"
PYTHON = ROOT / ".venv/bin/python"
CONTROLS = ("identity", "shuffle_control", "target_sample")


def environment(gpu, data):
    env = {k: v for k, v in os.environ.items() if not k.startswith("VECTORIAL_")}
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="4",
        PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "scripts/cluster"),
        HARNESS_LORA_BATCH="1",
        HARNESS_LORA_N_SAMPLES="4",
        HARNESS_LORA_MAX_NEW_TOKENS="255",
        HARNESS_LORA_TEMPERATURE="1.0",
        HARNESS_LORA_TOP_P="0.95",
        HARNESS_LORA_BF16="",
        HARNESS_INFERENCE_MODE="source",
        VECTORIAL_V4_SOURCE_CONTEXT=str(data / "source_context.json"),
    )
    return env


def plan(data=DATA, run=RUN):
    jobs = []
    common = [
        str(PYTHON),
        "-u",
        "-m",
        "transfer_eval.cli",
        "--data-dir",
        str(data / "evaluation"),
        "--run-dir",
        str(run / "evaluation"),
    ]
    for variant in VARIANTS:
        checkpoint = run / "checkpoints" / variant
        jobs.append(
            dict(
                stage="train",
                variant=variant,
                command=[
                    str(PYTHON),
                    "-u",
                    str(ROOT / "src/transfer_eval/methods/loreft/train.py"),
                    "--variant",
                    variant,
                    "--data-dir",
                    str(data / "training"),
                    "--ckpt-dir",
                    str(checkpoint),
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
                    "--grad-accum",
                    "8",
                    "--lr",
                    "0.004",
                    "--max-length",
                    "768",
                    "--prompt-budget",
                    "512",
                    "--completion-budget",
                    "256",
                    "--preserve-prompt",
                    "--completion-logits-only",
                    "--seed",
                    "17",
                ],
            )
        )
        for style in STYLES:
            jobs.append(
                dict(
                    stage="generate",
                    variant=variant,
                    style=style,
                    adapter=str(checkpoint / "best"),
                    command=common
                    + [
                        "transfer",
                        "--fn",
                        "loreft",
                        "--split",
                        "test",
                        "--n-samples",
                        "4",
                        "--tag",
                        f"{variant}_{style}",
                    ],
                )
            )
    jobs.append(
        dict(
            stage="controls",
            command=common
            + ["transfer", "--fn", *CONTROLS, "--split", "test", "--n-samples", "4"],
        )
    )
    jobs.append(
        dict(
            stage="evaluate",
            command=common
            + [
                "evaluate",
                "--split",
                "test",
                "--fn",
                *[f"loreft_{v}_{s}" for v in VARIANTS for s in STYLES],
                *CONTROLS,
                "--metrics",
                "semantic",
                "trm",
                "degeneracy",
                "--embedding-backend",
                "sentence-transformers",
                "--embedding-model",
                "google/embeddinggemma-300m",
                "--embedding-dim",
                "512",
                "--bootstrap-unit",
                "cell",
            ],
        )
    )
    jobs.append(
        dict(
            stage="summarize",
            command=[
                str(PYTHON),
                str(ROOT / "scripts/v4_subset/summarize.py"),
                "--run-dir",
                str(run),
            ],
        )
    )
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--gpu", type=int, default=0, choices=range(6))
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    jobs = plan(args.data_dir.resolve(), args.run_dir.resolve())
    for job in jobs:
        print(f"{job['stage']}: " + shlex.join(job["command"]))
        if job["stage"] == "generate":
            print(f"  adapter={job['adapter']} style={job['style']}")
    if not args.execute:
        print("Dry run only: four adapters, eight inference conditions. No jobs launched.")
        return
    from audit import audit

    audit(args.data_dir)
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(
            "Choose an empty run directory to avoid mixing or overwriting runs"
        )
    env = environment(args.gpu, args.data_dir.resolve())
    logs = args.run_dir / "logs"
    logs.mkdir(parents=True)
    (args.run_dir / "plan.json").write_text(json.dumps(jobs, indent=2) + "\n")
    for index, job in enumerate(jobs):
        job_env = dict(env)
        if job["stage"] == "generate":
            adapter = Path(job["adapter"])
            if not (adapter / "adapter.pt").exists():
                raise RuntimeError(f"No adapter beat the frozen base: {job['variant']}")
            job_env.update(
                HARNESS_LOREFT_ADAPTER=str(adapter), VECTORIAL_V4_STYLE=job["style"]
            )
        with (logs / f"{index:02d}-{job['stage']}.log").open("w") as log:
            subprocess.run(
                job["command"],
                env=job_env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


if __name__ == "__main__":
    main()
