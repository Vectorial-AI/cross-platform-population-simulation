"""Recover failed arms while adopting already-running workers without stopping them."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path

from method_grid import (
    DATA,
    DEFAULT_RUN,
    METHODS,
    PYTHON,
    ROOT,
    STYLES,
    VARIANTS,
    environment,
    finish,
    read,
    validate_outputs,
    write_json,
)


def live(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except FileNotFoundError:
        return False


def validate_completed(run, key):
    from transfer_eval.data.schema import TransferTask

    tasks = [TransferTask(**r) for r in read(DATA / "evaluation/tasks.test.jsonl")]
    method, variant = key.split(".")
    for style in STYLES:
        name = f"{method}_{variant}_{style}"
        rows = read(run / "evaluation" / f"outputs.{name}.test.jsonl")
        validate_outputs(rows, tasks)
        assert all(r["transfer_fn"] == name for r in rows)
        assert (run / "evaluation" / f"transfer_fn.{name}.json").exists()


def takeover(run):
    status = json.loads((run / "status.json").read_text())
    pid = status["pid"]
    adopted = {}
    if live(pid):
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if not any(x.endswith(b"/method_grid.py") for x in cmd) or b"--execute" not in cmd:
            raise RuntimeError("Refusing to take over an unrecognized controller")
        os.kill(pid, signal.SIGSTOP)  # Stop only status writes, never the GPU workers.
        try:
            status = json.loads((run / "status.json").read_text())
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    argv = entry.joinpath("cmdline").read_bytes().decode().split("\0")
                    if "--worker" not in argv or "--run-dir" not in argv:
                        continue
                    if Path(argv[argv.index("--run-dir") + 1]).resolve() != run:
                        continue
                    key = (
                        argv[argv.index("--worker") + 1]
                        + "."
                        + argv[argv.index("--variant") + 1]
                    )
                    if key in adopted:
                        raise RuntimeError(f"Duplicate active worker: {key}")
                    adopted[key] = int(entry.name)
                except (FileNotFoundError, PermissionError, UnicodeDecodeError):
                    continue
            write_json(run / "status.before-recovery.json", status)
            write_json(run / "adopted-workers.json", adopted)
            os.kill(pid, signal.SIGKILL)  # Parent only; its existing workers continue.
        except BaseException:
            if live(pid):
                os.kill(pid, signal.SIGCONT)
            raise
    status["previous_controller_pid"] = pid
    status["pid"] = os.getpid()
    status["state"] = "running"
    status["recovered_at"] = time.time()
    return status, adopted


def recover(run):
    status, adopted = takeover(run)
    lock = threading.Lock()
    pending = queue.Queue()
    initial = {}
    for method in METHODS:
        for variant in VARIANTS:
            key = f"{method}.{variant}"
            if key not in status["jobs"]:
                continue
            job = status["jobs"][key]
            if key in adopted:
                initial[job["gpu"]] = (key, adopted[key])
                job["adopted_pid"] = adopted[key]
            elif job["state"] == "complete":
                validate_completed(run, key)
            else:
                job.setdefault("previous_attempts", []).append(
                    {k: v for k, v in job.items() if k != "previous_attempts"}
                )
                job.update(
                    state="queued", retry_reason="Missing prompt_template metadata repaired"
                )
                for field in ["ended_at", "started_at", "returncode"]:
                    job.pop(field, None)
                pending.put((method, variant))
    write_json(run / "status.json", status)

    def mark(key, **fields):
        with lock:
            status["jobs"][key].update(fields)
            write_json(run / "status.json", status)

    def gpu_worker(gpu):
        if gpu in initial:
            key, pid = initial[gpu]
            while live(pid):
                time.sleep(5)
            try:
                validate_completed(run, key)
                mark(
                    key,
                    state="complete",
                    ended_at=time.time(),
                    completion_verified="Both output inventories and metadata validated after adopted worker exit",
                )
            except (OSError, ValueError, AssertionError) as exc:
                mark(key, state="failed", ended_at=time.time(), recovery_error=str(exc))
        env = environment(gpu, DATA)
        for key in ["VECTORIAL_V4_SOURCE_CONTEXT", "VECTORIAL_V4_STYLE"]:
            env.pop(key, None)
        env.update(OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
        while True:
            try:
                method, variant = pending.get_nowait()
            except queue.Empty:
                return
            key = f"{method}.{variant}"
            path = run / "logs" / f"{key}.log"
            if path.exists():
                path.rename(path.with_suffix(f".before-retry-{time.time_ns()}.log"))
            mark(key, state="running", gpu=gpu, started_at=time.time())
            with path.open("w") as log:
                result = subprocess.run(
                    [
                        str(PYTHON),
                        "-u",
                        str(ROOT / "scripts/v4_subset/method_grid.py"),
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

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(gpu_worker, range(8)))
    if any(j["state"] != "complete" for j in status["jobs"].values()):
        status["state"] = "failed"
        write_json(run / "status.json", status)
        raise RuntimeError("Worker failed; inspect logs")
    status["state"] = "evaluating"
    write_json(run / "status.json", status)
    try:
        finish(run)
    except Exception:
        status["state"] = "evaluation_failed"
        write_json(run / "status.json", status)
        raise
    status.update(state="complete", ended_at=time.time())
    write_json(run / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    recover(args.run_dir.resolve())
