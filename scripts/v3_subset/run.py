"""Local-only queue. Default prints commands; --execute launches the frozen study."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_v3/subset_study"
RUN = ROOT / "runs/v3-subset-study"
PYTHON = ROOT / ".venv/bin/python"
VARIANTS = ("target_lm", "target_lm_paired", "target_lm_trait_full", "target_lm_trait_short")


def environment(gpu):
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        HF_HOME="/path/to/user/.cache/huggingface",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="4",
        PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "scripts/cluster"),
        HARNESS_LORA_BATCH="1",
        HARNESS_LORA_N_SAMPLES="4",
        HARNESS_LORA_MAX_NEW_TOKENS="512",
        HARNESS_LORA_TEMPERATURE="1.0",
        HARNESS_LORA_TOP_P="0.95",
        HARNESS_LORA_BF16="",
    )


def train_command(arm, variant):
    return [
        str(PYTHON),
        "-u",
        str(ROOT / "src/transfer_eval/methods/loreft/train.py"),
        "--variant",
        variant,
        "--data-dir",
        str(DATA / arm / "training"),
        "--ckpt-dir",
        str(RUN / "checkpoints" / arm / variant),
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
        "8192",
        "--prompt-budget",
        "7679",
        "--completion-budget",
        "513",
        "--preserve-prompt",
        "--completion-logits-only",
        "--seed",
        "17",
    ]


def call(command, env, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(shlex.join(command) + "\n")
        f.flush()
        subprocess.run(
            command, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True
        )


def worker(gpu, jobs):
    env = environment(gpu)
    for arm, variant in jobs:
        log = RUN / "logs" / f"{arm}-{variant}.log"
        call(train_command(arm, variant), env, log)
        adapter = RUN / "checkpoints" / arm / variant / "best"
        if not (adapter / "adapter.pt").exists():
            raise RuntimeError(
                f"{arm}/{variant}: no adapter beat the frozen base on dev; evaluation stopped"
            )
        env.update(
            HARNESS_LOREFT_ADAPTER=str(adapter),
            HARNESS_INFERENCE_MODE="trait_source" if "trait" in variant else "source",
            HARNESS_TRAIT_PROFILE_FILE=str(
                DATA / arm / "training" / f"{variant}.profiles.json"
            )
            if "trait" in variant
            else "",
        )
        for direction in sorted((DATA / arm / "directions").iterdir()):
            call(
                [
                    str(PYTHON),
                    "-u",
                    "-m",
                    "transfer_eval.cli",
                    "--data-dir",
                    str(direction),
                    "--run-dir",
                    str(RUN / arm / direction.name),
                    "transfer",
                    "--fn",
                    "loreft",
                    "--split",
                    "heldout",
                    "--n-samples",
                    "4",
                    "--tag",
                    variant,
                ],
                env,
                log,
            )


def evaluate():
    env = environment(0)
    for arm in ("linkedin_reddit", "four_platform"):
        for directory in sorted((DATA / arm / "directions").iterdir()):
            common = [
                str(PYTHON),
                "-u",
                "-m",
                "transfer_eval.cli",
                "--data-dir",
                str(directory),
                "--run-dir",
                str(RUN / arm / directory.name),
            ]
            log = RUN / "logs" / f"evaluate-{arm}-{directory.name}.log"
            call(
                common
                + [
                    "transfer",
                    "--fn",
                    "identity",
                    "target_sample",
                    "shuffle_control",
                    "--split",
                    "heldout",
                    "--n-samples",
                    "4",
                ],
                env,
                log,
            )
            call(
                common
                + [
                    "evaluate",
                    "--split",
                    "heldout",
                    "--fn",
                    *[f"loreft_{v}" for v in VARIANTS],
                    "identity",
                    "target_sample",
                    "shuffle_control",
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
                env,
                log,
            )
    call([str(PYTHON), str(ROOT / "scripts/v3_subset/plot.py")], env, RUN / "logs/plot.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument(
        "--gpus",
        default="0,1,2,3,4,5",
        help="Comma-separated local GPU indices, restricted to 0–5",
    )
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(",")]
    if not gpus or len(set(gpus)) != len(gpus) or any(g < 0 or g > 5 for g in gpus):
        parser.error("--gpus must list distinct indices from 0 through 5")
    jobs = [(a, v) for a in ("linkedin_reddit", "four_platform") for v in VARIANTS]
    queues = [jobs[index :: len(gpus)] for index in range(len(gpus))]
    for gpu, queue in zip(gpus, queues, strict=True):
        for arm, variant in queue:
            print(f"GPU {gpu}: " + shlex.join(train_command(arm, variant)))
    if not args.execute:
        print("Dry run only. Add --execute to train, generate, evaluate, and plot.")
        return
    manifest = json.loads((DATA / "manifest.json").read_text())
    from build import sha

    for filename, expected in manifest["files"].items():
        if sha(DATA / filename) != expected:
            raise RuntimeError(f"Frozen input changed: {filename}")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() <= max(gpus):
        raise RuntimeError(
            "Selected local GPUs must be accessible; run on the host outside the restricted sandbox"
        )
    if not args.evaluate_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = [executor.submit(worker, g, q) for g, q in zip(gpus, queues, strict=True)]
            for future in futures:
                future.result()
    evaluate()


if __name__ == "__main__":
    main()
