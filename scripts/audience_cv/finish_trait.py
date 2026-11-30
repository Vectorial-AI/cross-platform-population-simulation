"""Resume fold 0 trait inference only, one independent direction per GPU."""
import concurrent.futures
import json
import queue

from run import (
    _CANCELLED,
    DATA,
    RUN,
    call,
    environment,
    inference_commands,
    inference_id,
    install_interrupt_handlers,
)
from tracker import Tracker


def main():
    install_interrupt_handlers()
    path = RUN / 'progress.json'
    saved = json.loads(path.read_text())
    backup = RUN / 'progress.before-trait-only.json'
    if not backup.exists():
        backup.write_text(json.dumps(saved, indent=2))
    tracker = Tracker(RUN / 'trait-inference-progress.json', [])
    tracker.path = path
    tracker.jobs = {j['id']: j for j in saved['jobs']}
    tracker.started_at = saved['started_at']
    work = queue.Queue()
    for cmd in inference_commands(DATA, RUN, 'fold-0', 'target_lm_trait'):
        job_id = inference_id('fold-0', 'target_lm_trait', cmd)
        sp, tp = cmd[cmd.index('--source') + 1], cmd[cmd.index('--target') + 1]
        condition = 'with_source' if '--with-source' in cmd else 'without_source'
        state_path = RUN / 'fold-0' / f'{sp}_to_{tp}' / f'state.loreft_target_lm_trait_{condition}.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get('complete'):
            tracker.jobs[job_id]['status'] = 'completed'
            continue
        tracker.jobs[job_id].update(status='queued', phase='queued', error=None)
        work.put((cmd, job_id))
    tracker.save()
    def worker(gpu):
        env = environment(str(gpu))
        env['HARNESS_PROGRESS'] = '1'
        while not _CANCELLED.is_set():
            try:
                cmd, job_id = work.get_nowait()
            except queue.Empty:
                return
            call(cmd, env, RUN / 'logs' / f'trait-only-gpu-{gpu}.log', tracker, job_id)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu) for gpu in range(4)]
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
