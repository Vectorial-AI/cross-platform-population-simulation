"""Read-only progress display for the V4 training and inference pipeline."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def read_text(path):
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def bar(value, total, width=20):
    filled = min(width, int(width * value / max(total, 1)))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def display(run):
    jobs = read_json(run / "plan.json")
    if not jobs:
        print("Waiting for the pipeline plan.")
        return
    logs = list((run / "logs").glob("[0-9][0-9]-*.log"))
    active = max((int(p.name[:2]) for p in logs), default=-1)
    parallel = read_json(run / "parallel_status.json")
    stage_states = parallel.get("stages", {})
    pipeline = read_text(run.parent / f"{run.name}.pipeline.log")
    active_text = (
        read_text(run / "logs" / f"{active:02d}-{jobs[active]['stage']}.log")
        if active >= 0
        else ""
    )
    failed = (
        bool(parallel.get("error"))
        or any(value == "failed" for value in stage_states.values())
        or (
            "Traceback (most recent call last)" in pipeline
            or "Traceback (most recent call last)" in active_text
        )
    )
    finished = (
        run / "source-cosine-vs-trm-embeddinggemma-300m-d512.pdf"
    ).exists() and not failed
    done = (
        sum(value in {"complete", "reused"} for value in stage_states.values())
        if parallel
        else len(jobs)
        if finished
        else max(0, active)
    )
    state = (
        "FAILED: see logs" if failed else "COMPLETE" if finished else "IN PROGRESS (from logs)"
    )
    print(f"V4 LinkedIn -> Reddit | LoReFT | {state}")
    print(f"Pipeline {bar(done, len(jobs))} {done}/{len(jobs)} stages complete\n")
    for index, job in enumerate(jobs):
        stage = job["stage"]
        completed = (
            stage_states.get(str(index)) in {"complete", "reused"}
            if parallel
            else index < active or finished
        )
        status = (
            stage_states.get(str(index), "queued")
            if parallel
            else (
                "done"
                if completed
                else "FAILED"
                if index == active and failed
                else "active"
                if index == active
                else "queued"
            )
        )
        if status == "complete":
            status = "done"
        if status == "running":
            status = "active"
        text = read_text(run / "logs" / f"{index:02d}-{stage}.log")
        if stage == "train":
            variant = job["variant"]
            metrics = read_json(run / "checkpoints" / variant / "metrics.json")
            if status == "reused":
                origin = read_json(run / "parallel_manifest.json").get("reused_adapter", {})
                print(f"{variant:20} train   {bar(1, 1)} reused")
                print(
                    f"  best dev {origin.get('best_dev_nll', float('nan')):.4f} "
                    f"at epoch {origin.get('best_epoch', '?')}"
                )
                continue
            epochs = [h for h in metrics.get("history", []) if h.get("epoch", 0) > 0]
            epoch = max((h["epoch"] for h in epochs), default=0)
            matches = re.findall(r"epoch (\d+) step (\d+)/(\d+)", text)
            steps = max([h.get("step", 0) for h in epochs] + [int(m[1]) for m in matches] + [0])
            total = int(matches[-1][2]) if matches else 504
            progress = bar(total if completed else steps, total)
            detail = f"epoch {epoch}/12 complete; step {steps}/{total} maximum"
            if metrics.get("stopped"):
                detail += "; early stop"
            if metrics.get("best_epoch", -1) >= 0:
                detail += (
                    f"; best dev {metrics['best_nll']:.4f} at epoch {metrics['best_epoch']}"
                )
            print(f"{variant:20} train   {progress} {status}\n  {detail}")
        elif stage == "generate":
            tag = f"{job['variant']}_{job['style']}"
            output = run / "evaluation" / f"outputs.loreft_{tag}.test.jsonl"
            rows = read_text(output).splitlines()
            matches = re.findall(r"lora: (\d+)/(\d+) draws", text)
            count = len(rows) if rows else int(matches[-1][0]) if matches else 0
            total = 384
            failures = sum(not json.loads(row).get("meta", {}).get("ok", True) for row in rows)
            extra = f"; {failures} failures" if rows else "; log estimate" if matches else ""
            print(
                f"  {job['style']:18} infer   {bar(count, total)} {count}/{total} {status}{extra}"
            )
        else:
            print(f"{stage:28} {bar(int(completed), 1)} {status}")
    if parallel:
        current = [int(i) for i, value in stage_states.items() if value == "running"]
        for index in sorted(current):
            current_log = run / "logs" / f"{index:02d}-{jobs[index]['stage']}.log"
            print(f"Current log: {current_log}")
        if parallel.get("error"):
            print(f"Pipeline error: {parallel['error']}")
    elif active >= 0:
        current_log = run / "logs" / "{:02d}-{}.log".format(active, jobs[active]["stage"])
        print(f"\nCurrent log: {current_log}")
    print("Training can stop before 12 epochs. Inference log counts may update only once per condition.")
    print("This display reads files only; it does not launch or change jobs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/v4-subset-study")
    display(parser.parse_args().run_dir)
