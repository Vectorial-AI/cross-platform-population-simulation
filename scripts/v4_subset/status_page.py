"""Read-only live dashboard for a method grid; never imports GPU libraries."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "runs/method-grid-source-only-20261010"


def progress(log: str):
    """Return phase and completed/total work from actual worker messages."""
    generations = re.findall(r"^\w+_(with_source|without_source)\s+(\d+)/(\d+)\s*$", log, re.M)
    if generations:
        seen = {}
        for style, done, _total in generations:
            seen[style] = int(done)
        total = int(generations[-1][2]) * 2
        return "Generating · both source conditions", sum(seen.values()), total
    steps = re.findall(r"epoch \d+ (?:micro|step) (\d+)/(\d+)", log)
    if steps:
        done, total = map(int, steps[-1])
        if "early stop" in log or "done: best dev" in log or "best adapter:" in log:
            return "Loading for generation", 0, 0
        return "Training · maximum epoch budget", done, total
    return "Loading / fitting", 0, 0


class Monitor:
    def __init__(self, run):
        self.run = run
        self.samples = {}
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        now = time.time()
        state = json.loads((self.run / "status.json").read_text())
        rows = []
        durations = {}
        for key, job in state["jobs"].items():
            if job["state"] == "complete":
                durations.setdefault(key.split(".")[0], []).append(
                    job["ended_at"] - job["started_at"]
                )
        for key, job in state["jobs"].items():
            path = self.run / "logs" / (key + ".log")
            log = path.read_text(errors="replace") if path.exists() else ""
            phase, done, total = progress(log)
            stage_eta = None
            samples = self.samples.setdefault((key, phase), [])
            if done and (not samples or samples[-1][1] != done):
                samples.append((now, done))
            if len(samples) >= 2:
                dt = samples[-1][0] - samples[0][0]
                rate = (samples[-1][1] - samples[0][1]) / max(dt, 1)
                stage_eta = max(0, (total - done) / rate - (now - samples[-1][0]))
            elif total and phase.startswith("Training"):
                # Timestamped training messages provide a rate immediately.
                matches = re.findall(
                    r"(\d\d):(\d\d):(\d\d)[^\n]*epoch \d+ (?:micro|step) (\d+)/(\d+)", log
                )
                if len(matches) >= 2:
                    first, last = matches[0], matches[-1]

                    def seconds(x):
                        return int(x[0]) * 3600 + int(x[1]) * 60 + int(x[2])

                    dt = (seconds(last) - seconds(first)) % 86400
                    delta = int(last[3]) - int(first[3])
                    if dt and delta > 0:
                        stage_eta = (total - done) * dt / delta
            elapsed = max(0, job.get("ended_at", now) - job.get("started_at", now))
            peers = durations.get(key.split(".")[0], [])
            job_eta = max(0, statistics.median(peers) - elapsed) if peers else None
            basis = "Same-method completed jobs" if peers else "Waiting for generation timings"
            if phase.startswith("Generating") and stage_eta is not None:
                job_eta, basis = stage_eta, "Observed generation rate; prompt lengths vary"
            if job["state"] in ("complete", "failed", "cancelled"):
                job_eta = 0 if job["state"] == "complete" else None
                stage_eta = None
                phase = job["state"].capitalize()
            if job["state"] == "queued":
                phase = "Queued"
                job_eta = None  # Duration is not time to finish while awaiting a GPU.
                basis = "Waiting for a GPU and same-method timings"
            rows.append(
                dict(
                    name=key,
                    **job,
                    phase=phase,
                    done=done,
                    total=total,
                    elapsed=elapsed,
                    stage_eta=stage_eta,
                    job_eta=job_eta,
                    basis=basis,
                    log_age=now - path.stat().st_mtime if path.exists() else None,
                    tail="\n".join(log.replace("\r", "\n").splitlines()[-12:]),
                )
            )
        # Mirror the FIFO scheduler only when every occupied GPU has an estimate.
        active = [r for r in rows if r["state"] == "running"]
        workers_eta = None
        if all(r["job_eta"] is not None for r in active):
            slots = [r["job_eta"] for r in active] + [0] * (8 - len(active))
            methods = ["soft_prompt", "lora", "loreft", "steering", "direct_prompt"]
            variants = ["target_lm", "target_lm_paired", "target_lm_aspect", "target_lm_trait"]
            queued = sorted(
                (r for r in rows if r["state"] == "queued"),
                key=lambda r: (
                    methods.index(r["name"].split(".")[0]),
                    variants.index(r["name"].split(".")[1]),
                ),
            )
            for row in queued:
                peers = durations.get(row["name"].split(".")[0], [])
                if not peers:
                    break  # Later start times depend on this unknown duration.
                slot = min(range(8), key=slots.__getitem__)
                slots[slot] += statistics.median(peers)
                row["job_eta"] = slots[slot]
                row["basis"] = "FIFO GPU queue + same-method completed jobs"
            else:
                if not any(r["state"] in ("failed", "cancelled") for r in rows):
                    workers_eta = max(slots)
        pid = state.get("pid")
        alive = bool(pid and Path(f"/proc/{pid}").exists())
        return dict(
            run=self.run.name,
            state=state["state"],
            alive=alive,
            now=now,
            started_at=state.get("started_at"),
            workers_eta=workers_eta,
            jobs=rows,
        )


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Transfer experiment · live status</title><style>
:root{color-scheme:dark}body{margin:0;background:#0d1420;color:#e5ecf5;font:15px system-ui}main{max-width:1500px;margin:auto;padding:36px}h1{font-size:29px;margin-bottom:8px}.muted,small{color:#9daec3}#cards{display:flex;gap:16px;margin:26px 0;flex-wrap:wrap}.card{background:#172234;border:1px solid #2c3b50;padding:18px 24px;border-radius:12px;min-width:130px}.card b{display:block;font-size:26px;margin-top:8px}table{border-collapse:collapse;width:100%;background:#121d2d}th,td{text-align:left;padding:14px;border-bottom:1px solid #2c3b50;vertical-align:top}th{color:#a7bbd4;font-size:12px;text-transform:uppercase}.running{color:#67dbb4}.complete{color:#79b9ff}.failed,.cancelled,.error{color:#ff918d}progress{width:160px;height:8px;accent-color:#67dbb4;display:block;margin:8px 0}details{max-width:360px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}#scroll{overflow:auto}footer{margin:22px 0;line-height:1.7}#error{color:#ff918d}</style>
<main><div class="muted">LINKEDIN → REDDIT · LIVE RUN</div><h1>Method grid progress</h1><div id="run" class="muted"></div><p id="error"></p><div id="cards"></div><div id="scroll"><table><thead><tr><th>Method / context</th><th>Status / GPU</th><th>Stage progress</th><th>Elapsed</th><th>Stage remaining</th><th>Job completion ETA</th><th>Latest activity</th></tr></thead><tbody id="rows"></tbody></table></div>
<footer class="muted">Refreshes every 10 seconds. Training estimates assume the maximum epoch budget; early stopping can finish sooner. Generation estimates use observed throughput and can change with prompt length. Queued jobs show no finish time until their start and runtime can be estimated. Final metrics evaluation runs after all jobs; its completion time is not yet measurable. Direct paired prompting shares the base outputs; the three reference controls are produced after the workers finish.</footer></main>
<script>
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const dur=s=>s==null?'Estimating…':s<60?Math.ceil(s)+'s':s<3600?Math.ceil(s/60)+'m':(s/3600).toFixed(1)+'h';
async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(await r.text());const d=await r.json();document.querySelector('#error').textContent=(!d.alive&&['running','evaluating'].includes(d.state))?'Controller process is no longer running. Saved status may be stale.':'';document.querySelector('#run').textContent=d.run+' · '+d.state+' · updated '+new Date(d.now*1000).toLocaleTimeString();
const count=s=>d.jobs.filter(j=>j.state===s).length;document.querySelector('#cards').innerHTML=[['Completed',count('complete')+' / '+d.jobs.length],['Running',count('running')],['Queued',count('queued')],['Failed',count('failed')],['Run elapsed',dur(d.now-d.started_at)],['Workers remaining',dur(d.workers_eta)],['Full run ETA',d.state==='complete'?'Complete':'Evaluation ETA pending']].map(([a,b])=>`<div class="card">${a}<b>${b}</b></div>`).join('');
document.querySelector('#rows').innerHTML=d.jobs.map(j=>`<tr><td><strong>${esc(j.name.split('.')[0])}</strong><br><small>${esc(j.name.split('.')[1])}</small></td><td class="${esc(j.state)}">${esc(j.state)}<br><small>${j.gpu==null?'':'GPU '+j.gpu}</small></td><td>${esc(j.phase)}${j.total&&j.state==='running'?`<progress value="${j.done}" max="${j.total}"></progress><small>${j.done.toLocaleString()} / ${j.total.toLocaleString()} (${Math.round(j.done/j.total*100)}%)</small>`:''}</td><td>${j.started_at?dur(j.elapsed):'—'}</td><td>${j.state==='running'?dur(j.stage_eta):'—'}</td><td>${j.state==='complete'?'Complete':j.state==='failed'?'Failed':j.job_eta==null?'Not yet measurable': '~'+dur(j.job_eta)+' · '+new Date((d.now+j.job_eta)*1000).toLocaleTimeString()}<br><small>${esc(j.basis)}</small></td><td>${j.log_age==null?'—':dur(j.log_age)+' ago'}<details><summary>Log tail</summary><pre>${esc(j.tail)}</pre></details></td></tr>`).join('');
}catch(e){document.querySelector('#error').textContent='Connection unavailable; displayed values may be stale. '+e.message;}}
refresh();setInterval(refresh,10000);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    monitor = Monitor(args.run_dir.resolve())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path == "/":
                    body, kind = PAGE.encode(), "text/html; charset=utf-8"
                elif self.path == "/api/status":
                    body, kind = json.dumps(monitor.snapshot()).encode(), "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (OSError, ValueError) as exc:
                self.send_error(503, str(exc))

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Status page: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
