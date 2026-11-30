"""Live per-combination status and measured phase ETA, persisted atomically."""
from __future__ import annotations

import copy
import json
import threading
import time
from collections import Counter
from pathlib import Path


def duration(seconds):
    if seconds is None:
        return "estimating"
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return (f"{days}d " if days else "") + f"{hours:02}:{minutes:02}:{seconds:02}"


class Tracker:
    def __init__(self, path: Path, jobs, clock=time.monotonic, wall=time.time):
        self.path, self.clock, self.wall = path, clock, wall
        self.lock = threading.RLock()
        self.started = clock()
        self.started_at = wall()
        self.jobs = {j["id"]: dict(j, status="queued", phase="queued", started_at=None,
                                 elapsed_seconds=0, eta_seconds=None) for j in jobs}
        self.timers = {}
        self.meters = {}
        self.save()

    def start(self, job_id, **details):
        with self.lock:
            if self.jobs[job_id]['status'] == 'running':
                self.jobs[job_id].update(details)
                self.save()
                return
            self.timers[job_id] = self.clock()
            self.jobs[job_id].update(status="running", phase="starting", started_at=self.wall(),
                                     finished_at=None, error=None, **details)
            self.meters.pop(job_id, None)
            self.save()

    def update(self, job_id, event):
        with self.lock:
            job = self.jobs[job_id]
            now = self.clock()
            phase = event["phase"]
            done, total = event.get("completed"), event.get("total")
            meters = self.meters.setdefault(job_id, {})
            meter = meters.get(phase)
            if meter is None or (done is not None and done < meter["last_done"]):
                meter = dict(phase=phase, start=now, initial_done=done or 0, last_done=done or 0)
                meters[phase] = meter
            rate = None
            eta = None
            if done is not None:
                measured = done - meter["initial_done"]
                seconds = now - meter["start"]
                if measured > 0 and seconds > 0:
                    rate = measured / seconds
                    if total is not None:
                        eta = max(0, total - done) / rate
                if total is not None and done >= total:
                    eta = 0
                meter["last_done"] = done
            job.update(event, rate_per_second=rate, eta_seconds=eta)
            job["run_eta_seconds"] = eta if job.get("kind") == "inference" else None
            if phase == "validation" and total and done == total:
                job["validation_seconds"] = now - meter["start"]
            if phase == "training epoch" and rate:
                job["training_steps_per_second"] = rate
            if job.get("kind") == "training" and job.get("training_steps_per_second"):
                remaining = max(0, job.get("planned_optimizer_steps", 0) - job.get("optimizer_step", 0))
                epochs_left = max(0, job.get("max_epochs", 0) - job.get("epoch", 1) + 1)
                validation = job.get("validation_seconds")
                if validation is not None:
                    validation_remaining = epochs_left * validation
                    if phase == 'validation' and eta is not None:
                        validation_remaining = max(0, epochs_left - 1) * validation + eta
                    job["run_eta_seconds"] = remaining / job["training_steps_per_second"] + validation_remaining
                    job["run_eta_note"] = "Estimate through maximum epochs, including validation; early stopping may finish sooner"
            self.save()

    def finish(self, job_id, status="completed", error=None):
        with self.lock:
            job = self.jobs[job_id]
            if job_id in self.timers:
                job["elapsed_seconds"] = self.clock() - self.timers.pop(job_id)
            job.update(status=status, finished_at=self.wall(), error=error,
                       eta_seconds=0 if status == "completed" else None,
                       run_eta_seconds=0 if status == "completed" else None)
            self.save()

    def block(self, job_ids, error):
        with self.lock:
            for job_id in job_ids:
                if self.jobs[job_id]["status"] == "queued":
                    self.jobs[job_id].update(status="blocked", phase="blocked", error=error)
            self.save()

    def snapshot(self):
        with self.lock:
            now = self.clock()
            for job_id, started in self.timers.items():
                self.jobs[job_id]["elapsed_seconds"] = now - started
            jobs = copy.deepcopy(list(self.jobs.values()))
            return dict(started_at=self.started_at, updated_at=self.wall(),
                        elapsed_seconds=now - self.started, jobs=jobs,
                        counts=dict(Counter(j["status"] for j in jobs)),
                        eta_note="Measured current-phase ETA. Training may stop early. Queued-run ETAs are unknown until measured.")

    def save(self):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.snapshot(), indent=2, sort_keys=True) + "\n")
            temporary.replace(self.path)


def render(snapshot, all_jobs=False, pattern=""):
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(snapshot["counts"].items()))
    lines = [f"Experiment elapsed {duration(snapshot['elapsed_seconds'])} | {counts}",
             "Combination | Status / phase | Progress | Elapsed | Phase ETA | Run ETA"]
    for job in snapshot["jobs"]:
        if pattern and pattern not in job["id"]:
            continue
        if not all_jobs and not pattern and job["status"] in {"queued", "completed"}:
            continue
        done, total = job.get("completed"), job.get("total")
        progress = "—" if done is None else f"{done:,}" + (f"/{total:,} ({100*done/total:.1f}%)" if total else "") + f" {job.get('unit', '')}"
        elapsed = job["elapsed_seconds"]
        if job["status"] == "running" and job.get("started_at") is not None:
            elapsed += max(0, time.time() - snapshot["updated_at"])
        phase = job['phase'] + (f" {job['epoch']}/{job['max_epochs']}" if job['phase'] == 'training epoch' else '')
        if job['phase'] == 'preparing audiences in parallel':
            phase += f" ({job['completed_audiences']}/{job['total_audiences']} audiences complete, {job['workers']} workers)"
        lines.append(f"{job['id']} | {job['status']} / {phase} | {progress} | {duration(elapsed)} | {duration(job.get('eta_seconds'))} | {duration(job.get('run_eta_seconds'))}")
        if job.get("error") and job["status"] in {"failed", "blocked", "interrupted"}:
            lines.append(f"  Error: {job['error']}")
    lines.append(snapshot["eta_note"])
    return "\n".join(lines)
