"""Live progress for a method-grid run: phase, percent complete and ETA per job.

    .venv/bin/python scripts/v4_subset/progress.py RUN_DIR            # print once
    .venv/bin/python scripts/v4_subset/progress.py RUN_DIR --watch 30 # refresh every 30 s

Percentages are parsed from each job's log. Training progress is measured against
the maximum epoch count, so a job that stops early jumps forward and its training
ETA is an upper bound. A job's ETA extrapolates its own elapsed time over its
percent complete, using fixed phase weights, so treat it as an estimate.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

STYLES = ("with_source", "without_source")
TRAINED = ("soft_prompt", "lora", "loreft")
# Share of a job's wall time spent in each phase (estimates).
WEIGHTS = {
    "trained": {"train": 0.8, "generate": 0.2},
    "steering": {"fit": 0.3, "select": 0.4, "generate": 0.3},
    "direct_prompt": {"generate": 1.0},
}
SELECTION_POINTS = 10  # (16, 0.0) plus 3 layers x 3 alphas in fit_steering

TRAIN_STEP = re.compile(r"\b(?:micro|step) (\d+)/(\d+)\b")
FIT = re.compile(r"steering fit (\d+)/(\d+)")
GEN = re.compile(r"^\S+_(with_source|without_source) (\d+)/(\d+)$")


def fmt(seconds):
    if seconds is None:
        return "-"
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_log(path, method):
    """Return (phase, fraction of the whole job complete, detail)."""
    try:
        text = path.read_text(errors="replace")
    except FileNotFoundError:
        return "starting", 0.0, ""
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
    train = fit = None
    selected = 0
    gen = {}
    stopped = False
    for line in lines:
        if m := GEN.search(line):
            gen[m.group(1)] = (int(m.group(2)), int(m.group(3)))
        elif m := FIT.search(line):
            fit = (int(m.group(1)), int(m.group(2)))
        elif "steering selection" in line:
            selected += 1
        elif "early stop" in line:
            stopped = True
        elif m := TRAIN_STEP.search(line):
            train = (int(m.group(1)), int(m.group(2)))

    gen_frac = 0.0
    gen_detail = ""
    for i, style in enumerate(STYLES):
        if style in gen:
            done, total = gen[style]
            gen_frac = (i + done / total) / len(STYLES)
            gen_detail = f"{style} {done}/{total}"

    if method in TRAINED:
        w = WEIGHTS["trained"]
        if gen:
            return "generate", w["train"] + w["generate"] * gen_frac, gen_detail
        if stopped:
            return "load+generate", w["train"], "early-stopped"
        if train:
            done, total = train
            return "train", w["train"] * done / total, f"step {done}/{total} (max epochs)"
        return "train (setup)", 0.0, ""
    if method == "steering":
        w = WEIGHTS["steering"]
        if gen:
            return "generate", w["fit"] + w["select"] + w["generate"] * gen_frac, gen_detail
        if selected:
            frac = min(selected / SELECTION_POINTS, 1.0)
            return "select", w["fit"] + w["select"] * frac, f"{selected}/{SELECTION_POINTS} grid"
        if fit:
            done, total = fit
            return "fit", w["fit"] * done / total, f"row {done}/{total}"
        return "load", 0.0, ""
    if gen:
        return "generate", gen_frac, gen_detail
    return "load", 0.0, ""


def gpu_memory():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except Exception:
        return []
    return [line.split(", ") for line in out.strip().splitlines()]


def report(run):
    status_path = run / "status.json"
    if not status_path.exists():
        return f"{run}: not launched (no status.json)"
    status = json.loads(status_path.read_text())
    now = time.time()
    rows, durations, etas = [], [], []
    for key, job in sorted(status["jobs"].items()):
        method = key.split(".")[0]
        state = job["state"]
        started = job.get("started_at")
        if state == "running":
            phase, frac, detail = parse_log(run / "logs" / f"{key}.log", method)
            elapsed = now - started
            eta = elapsed / frac * (1 - frac) if frac > 0.01 else None
            if eta is not None:
                etas.append(eta)
            rows.append((key, state, job.get("gpu", "-"), phase, f"{100 * frac:5.1f}%",
                         fmt(elapsed), fmt(eta), detail))
        elif state in ("complete", "failed"):
            duration = job["ended_at"] - started
            if state == "complete":
                durations.append(duration)
            rows.append((key, state, job.get("gpu", "-"), "-",
                         "100.0%" if state == "complete" else "-", fmt(duration), "-",
                         f"returncode {job.get('returncode')}"))
        else:
            rows.append((key, state, "-", "-", "0.0%", "-", "-", ""))

    states = [j["state"] for j in status["jobs"].values()]
    done = states.count("complete")
    queued = states.count("queued")
    elapsed = (status.get("ended_at") or now) - status["started_at"]
    # Rough run ETA: each queued job takes the slot that frees up first and runs
    # for the mean completed-job duration (zero until a job completes).
    typical = sum(durations) / len(durations) if durations else 0.0
    run_eta = None
    if status["state"] == "running" and etas:
        finish = sorted(etas)
        for _ in range(queued):
            finish = sorted(finish[1:] + [finish[0] + typical])
        run_eta = max(finish)

    header = ("job", "state", "gpu", "phase", "done", "elapsed", "eta", "detail")
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True))  # noqa: E731
    out = [
        f"run      {run}",
        f"state    {status['state']}   jobs {done}/{len(states)} complete, "
        f"{states.count('running')} running, {queued} queued, {states.count('failed')} failed",
        f"elapsed  {fmt(elapsed)}   run ETA (jobs only, excl. evaluation) {fmt(run_eta)}",
        "",
        line(header),
        line(["-" * w for w in widths]),
        *[line(r) for r in rows],
    ]
    if status["state"] == "evaluating":
        out += ["", "all jobs done; scoring (see logs/evaluate.log)"]
    gpus = gpu_memory()
    if gpus:
        out += ["", "gpu  mem used / total (MiB)  util"]
        out += [f"{i:>3}  {u:>7} / {t:<7}            {g}%" for i, u, t, g in gpus]
    out += ["", f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}  "
                "(ETAs are estimates; training ETAs assume no early stop)"]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--watch", type=float, metavar="SECONDS",
                        help="Refresh every SECONDS until the run ends")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not args.watch:
        print(report(run))
        return
    while True:
        text = report(run)
        print("\033[2J\033[H" + text, flush=True)
        status = run / "status.json"
        if status.exists() and json.loads(status.read_text())["state"] not in (
            "running", "evaluating"
        ):
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
