"""Dry-run by default; --execute runs joint four-platform models on all local GPUs."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from build import DATA, PLATFORMS, ROOT, VARIANTS, sha, write
from tracker import Tracker, render

from transfer_eval.progress import PREFIX

PYTHON = ROOT / '.venv/bin/python'
RUN = ROOT / 'runs/audience-cv-75k/results'
_CANCELLED = threading.Event()
_PROCESSES = {}
_PROCESS_LOCK = threading.Lock()


def cancel_running_calls():
    _CANCELLED.set()
    with _PROCESS_LOCK:
        processes = list(_PROCESSES.values())
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def install_interrupt_handlers():
    def interrupted(signum, frame):
        cancel_running_calls()
        raise KeyboardInterrupt('Experiment launch interrupted')
    return {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}


def train_command(data, run, fold, variant, tokenize_workers=4):
    return [str(PYTHON), '-u', str(ROOT / 'src/transfer_eval/methods/loreft/train.py'), '--variant', variant, '--data-dir', str(data / fold / 'training'), '--ckpt-dir', str(run / fold / 'checkpoints' / variant), '--epochs', '12', '--patience', '3', '--rank', '4', '--layers', 'all', '--first-n', '1', '--last-n', '1', '--grad-accum', '8', '--batch-size', 'auto', '--eval-batch-size', 'auto', '--tokenize-workers', str(tokenize_workers), '--lr', '0.004', '--max-length', '2304', '--prompt-budget', '2048', '--completion-budget', '256', '--preserve-prompt', '--budget-source-text', '--completion-logits-only', '--seed', '17']


def inference_commands(data, run, fold, variant):
    for with_source in (False, True):
        for sp in PLATFORMS:
            for tp in PLATFORMS:
                if sp == tp:
                    continue
                yield [str(PYTHON), '-u', str(ROOT / 'scripts/audience_cv/infer.py'), '--data', str(data), '--run', str(run), '--fold', fold.split('-')[-1], '--variant', variant, '--source', sp, '--target', tp] + (['--with-source'] if with_source else [])


def audit(data):
    manifest = json.loads((data / 'manifest.json').read_text())
    if manifest['design'] != 'full four-platform partial audience cross-validation' or manifest['platforms'] != list(PLATFORMS) or len(manifest['folds']) != 3:
        raise ValueError('Unexpected experiment design')
    tested = set()
    if manifest.get('post_limit') != 75000 or manifest.get('prompt_budget') != 2048 or manifest.get('trait_policy') != 'full-profile-or-first-two-descriptions-per-trait-v1':
        raise RuntimeError('This launcher requires the new 75k corpus, 2048-token prompts, and full trait profiles; build a new dataset')
    for split in manifest['folds']:
        train, test = set(split['train']), set(split['test'])
        if len(train) != 23 or len(test) != 6 or train & test or tested & test:
            raise ValueError('Audience split overlap or count mismatch')
        tested.update(test)
    for file, expected in manifest['files'].items():
        if sha(data / file) != expected:
            raise RuntimeError(f'Frozen input changed: {file}')
    return manifest


def environment(gpu):
    env = dict(os.environ)
    for key in ('HARNESS_LORA_BF16', 'HARNESS_LOREFT_SOURCE_FREE', 'HARNESS_INFERENCE_MODE', 'HARNESS_LOREFT_ADAPTER', 'HARNESS_ASPECT_PROFILE_FILE', 'HARNESS_TRAIT_PROFILE_FILE', 'HARNESS_PROMPT_TOKEN_BUDGET'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONPATH=str(ROOT / 'src'))
    return env


def check_model_cache():
    from huggingface_hub import snapshot_download
    directory = Path(snapshot_download('meta-llama/Llama-3.1-8B-Instruct', local_files_only=True))
    if not (directory / 'config.json').exists():
        raise FileNotFoundError('Cached Llama config.json is missing')
    index = directory / 'model.safetensors.index.json'
    shards = set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    if not all((directory / shard).is_file() for shard in shards):
        raise FileNotFoundError('Llama model weights are not fully cached')


def call(command, env, log, tracker=None, job_id=None, finish_on_success=True):
    if _CANCELLED.is_set():
        raise KeyboardInterrupt('Experiment launch interrupted')
    log.parent.mkdir(parents=True, exist_ok=True)
    if tracker is not None:
        tracker.start(job_id, log=str(log), command=command)
    with log.open('a') as f:
        f.write(shlex.join(command) + '\n')
        f.flush()
        try:
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True) as process:
                with _PROCESS_LOCK:
                    _PROCESSES[process.pid] = process
                if _CANCELLED.is_set():
                    os.killpg(process.pid, signal.SIGTERM)
                for line in process.stdout:
                    f.write(line)
                    f.flush()
                    if tracker is not None and line.startswith(PREFIX):
                        try:
                            event = json.loads(line[len(PREFIX):])
                            tracker.update(job_id, event)
                        except (ValueError, KeyError, TypeError):
                            f.write('Tracker ignored a malformed progress event\n')
                returncode = process.wait()
                if returncode in (-signal.SIGINT, -signal.SIGTERM) or _CANCELLED.is_set():
                    cancel_running_calls()
                    raise KeyboardInterrupt('Experiment subprocess interrupted')
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
        except BaseException as exc:
            if tracker is not None:
                tracker.finish(job_id, 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', str(exc))
            raise
        finally:
            with _PROCESS_LOCK:
                if 'process' in locals():
                    _PROCESSES.pop(process.pid, None)
    if tracker is not None and finish_on_success:
        tracker.finish(job_id)


def inference_id(fold, variant, command):
    source = command[command.index('--source') + 1]
    target = command[command.index('--target') + 1]
    condition = 'with_source' if '--with-source' in command else 'without_source'
    return f'{fold}/{variant}/inference/{condition}/{source}_to_{target}'


def planned_jobs(data, run):
    result = [dict(id='preparation', kind='preparation')]
    for i in range(3):
        fold = f'fold-{i}'
        for variant in VARIANTS:
            result.append(dict(id=f'{fold}/{variant}/training', kind='training', fold=fold, variant=variant))
            for command in inference_commands(data, run, fold, variant):
                result.append(dict(id=inference_id(fold, variant, command), kind='inference', fold=fold, variant=variant,
                                   source=command[command.index('--source')+1], target=command[command.index('--target')+1],
                                   source_post_in_prompt='--with-source' in command))
    return result


def worker(gpu, jobs, data, run, tracker, tokenize_workers=4):
    env = environment(gpu)
    env['HARNESS_PROGRESS'] = '1'
    errors = []
    while True:
        if _CANCELLED.is_set():
            return errors
        try:
            fold, variant = jobs.get_nowait()
        except queue.Empty:
            return errors
        log = run / 'logs' / f'{fold}-{variant}.log'
        train_id = f'{fold}/{variant}/training'
        commands = list(inference_commands(data, run, fold, variant))
        ids = [inference_id(fold, variant, c) for c in commands]
        try:
            call(train_command(data, run, fold, variant, tokenize_workers), env, log, tracker, train_id)
            adapter = run / fold / 'checkpoints' / variant / 'best'
            if not (adapter / 'adapter.pt').exists():
                tracker.finish(train_id, 'failed', 'Training did not produce a best adapter checkpoint')
                raise RuntimeError(f'{fold}/{variant}: missing best trained adapter checkpoint')
        except Exception as exc:
            tracker.block(ids, f'Training dependency failed: {exc}')
            errors.append(str(exc))
        else:
            for command, job_id in zip(commands, ids, strict=True):
                try:
                    call(command, env, log, tracker, job_id)
                except Exception as exc:
                    errors.append(str(exc))
        finally:
            jobs.task_done()


def display_loop(tracker, stop, args):
    while not stop.is_set():
        tracker.save()
        if sys.stdout.isatty():
            print('\033[2J\033[H', end='')
        print(render(tracker.snapshot(), args.all, args.filter), flush=True)
        stop.wait(args.refresh)


def status(args):
    path = args.run.resolve() / 'progress.json'
    while True:
        if path.exists():
            if args.watch and sys.stdout.isatty():
                print('\033[2J\033[H', end='')
            print(render(json.loads(path.read_text()), args.all, args.filter), flush=True)
        else:
            print(f'No run has started; no tracker file at {path}', flush=True)
        if not args.watch:
            return
        time.sleep(args.refresh)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--audit', action='store_true')
    p.add_argument('--prepare', action='store_true', help='CPU-only training materialization; cached tokenizer required')
    p.add_argument('--tokenize-workers', type=int, default=4, help='Tokenizer CPU workers per training process (default: 4)')
    p.add_argument('--prepare-workers', type=int, default=4, help='Parallel CPU audience workers (default: 4)')
    p.add_argument('--status', action='store_true', help='Show persisted per-combination progress; starts no jobs')
    p.add_argument('--watch', action='store_true', help='Continuously show progress; starts no jobs')
    p.add_argument('--all', action='store_true', help='Include every queued and completed combination')
    p.add_argument('--filter', default='', help='Show combination IDs containing this text')
    p.add_argument('--refresh', type=float, default=5, help='Progress display refresh interval in seconds')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--run', type=Path, default=RUN)
    args = p.parse_args()
    if args.tokenize_workers < 1:
        p.error('--tokenize-workers must be positive')
    if args.prepare_workers < 1:
        p.error('--prepare-workers must be positive')
    if args.refresh <= 0:
        p.error('--refresh must be positive')
    if args.status or args.watch:
        if args.execute or args.prepare:
            p.error('--status/--watch cannot launch or prepare jobs')
        status(args)
        return
    _CANCELLED.clear()
    previous_handlers = install_interrupt_handlers()
    data, run = args.data.resolve(), args.run.resolve()
    jobs = [(f'fold-{i}', v) for i in range(3) for v in VARIANTS]
    tracker = None
    stop = threading.Event()
    monitor = None
    if args.prepare or args.execute:
        tracker = Tracker(run / 'progress.json', planned_jobs(data, run) if args.execute else [dict(id='preparation', kind='preparation')])
        tracker.start('preparation')
        tracker.update('preparation', dict(phase='auditing frozen inputs'))
        monitor = threading.Thread(target=display_loop, args=(tracker, stop, args), daemon=True)
        monitor.start()
    try:
        launch(args, data, run, jobs, tracker)
    except BaseException as exc:
        if tracker is not None:
            for job in tracker.snapshot()['jobs']:
                if job['status'] == 'running':
                    tracker.finish(job['id'], 'failed', str(exc))
            tracker.block([j['id'] for j in tracker.snapshot()['jobs']], f'Launch interrupted: {exc}')
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        stop.set()
        if monitor is not None:
            monitor.join()
            tracker.save()
            print(render(tracker.snapshot(), args.all, args.filter), flush=True)


def launch(args, data, run, jobs, tracker):
    if args.audit or args.prepare or args.execute:
        manifest = audit(data)
        if not args.prepare and not args.execute:
            print(json.dumps(dict(retained_posts=manifest['retained_posts'], training_materialized=manifest['training_materialized'], inventory=manifest['inventory']), indent=2))
    if args.prepare or args.execute:
        if not manifest['training_materialized']:
            env = dict(os.environ, HARNESS_PROGRESS='1')
            call([str(PYTHON), '-u', str(ROOT / 'scripts/audience_cv/build.py'), '--out', str(data), '--materialize', '--workers', str(args.prepare_workers)], env, run / 'logs/preparation.log', tracker, 'preparation', finish_on_success=False)
            tracker.update('preparation', dict(phase='verifying prepared inputs'))
            manifest = audit(data)
        tracker.finish('preparation')
    if not args.execute:
        if args.prepare:
            return
        for fold, variant in jobs:
            print(shlex.join(train_command(data, run, fold, variant, args.tokenize_workers)))
            for command in inference_commands(data, run, fold, variant):
                print(shlex.join(command))
        print('Dry run only: 12 joint adapters; 288 inference jobs across 12 directions. --execute uses every visible GPU.')
        return
    check_model_cache()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU devices are unavailable; execute in the host context')
    inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
    if inherited is not None:
        gpus = inherited.split(',')
    else:
        result = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, check=True)
        gpus = result.stdout.splitlines()
    if not gpus or len(gpus) != torch.cuda.device_count() or len(set(gpus)) != len(gpus):
        raise RuntimeError('Visible GPU inventory mismatch')
    inventory = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,uuid', '--format=csv'], capture_output=True, text=True, check=True).stdout
    write(run / 'launch.json', dict(gpus=gpus, inventory=inventory, jobs=jobs, data_manifest_sha256=sha(data / 'manifest.json')))
    work = queue.Queue()
    for job in jobs:
        work.put(job)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(worker, gpu, work, data, run, tracker, args.tokenize_workers) for gpu in gpus]
        errors = []
        for future in futures:
            errors.extend(future.result())
    if errors:
        raise RuntimeError(f'{len(errors)} combinations failed; see {run / "progress.json"} and logs')


if __name__ == '__main__':
    main()
