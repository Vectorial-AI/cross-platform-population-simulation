"""Per-combination tracking, measured ETA, and subprocess failures without GPUs."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from transfer_eval.progress import PREFIX, emit_progress

DIRECTORY = Path(__file__).resolve().parents[1] / 'scripts/audience_cv'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tracker_module = load('tracker_fixture', DIRECTORY / 'tracker.py')


def launcher(monkeypatch):
    monkeypatch.setitem(sys.modules, 'build', load('build_tracker_fixture', DIRECTORY / 'build.py'))
    monkeypatch.setitem(sys.modules, 'tracker', tracker_module)
    return load('launcher_tracker_fixture', DIRECTORY / 'run.py')


def test_resumed_inference_eta_uses_only_new_samples(tmp_path):
    now = [0.0]
    t = tracker_module.Tracker(tmp_path / 'progress.json', [{'id': 'fold-1/trait/inference/with_source/twitter_to_quora', 'kind': 'inference'}], clock=lambda: now[0])
    job_id = next(iter(t.jobs))
    t.start(job_id)
    t.update(job_id, dict(phase='inference', completed=800, total=1000, unit='samples'))
    assert t.jobs[job_id]['eta_seconds'] is None
    now[0] = 10
    t.update(job_id, dict(phase='inference', completed=900, total=1000, unit='samples'))
    assert t.jobs[job_id]['rate_per_second'] == 10
    assert t.jobs[job_id]['run_eta_seconds'] == 10
    t.finish(job_id)
    snapshot = json.loads(t.path.read_text())
    assert snapshot['jobs'][0]['elapsed_seconds'] == 10
    assert snapshot['jobs'][0]['run_eta_seconds'] == 0


def test_training_eta_includes_validation_and_phase_restarts(tmp_path):
    now = [0.0]
    t = tracker_module.Tracker(tmp_path / 'progress.json', [{'id': 'train', 'kind': 'training'}], clock=lambda: now[0])
    t.start('train')
    t.update('train', dict(phase='validation', completed=0, total=20))
    now[0] = 2
    t.update('train', dict(phase='validation', completed=20, total=20))
    t.update('train', dict(phase='training epoch', completed=0, total=10, epoch=1, max_epochs=2, optimizer_step=0, planned_optimizer_steps=20))
    now[0] = 6
    t.update('train', dict(phase='training epoch', completed=2, total=10, optimizer_step=2))
    assert t.jobs['train']['eta_seconds'] == 16
    assert t.jobs['train']['run_eta_seconds'] == 40  # 18 steps / .5 + two 2s validations
    t.update('train', dict(phase='saving checkpoint', completed=None, total=None))
    now[0] = 8
    t.update('train', dict(phase='training epoch', completed=3, total=10, optimizer_step=3))
    assert t.jobs['train']['rate_per_second'] == .5  # includes checkpoint time
    now[0] = 30
    t.update('train', dict(phase='training epoch', completed=0, total=10, epoch=2))
    assert t.jobs['train']['eta_seconds'] is None


def test_plan_separates_all_combinations_and_blocks_dependencies(tmp_path, monkeypatch):
    run = launcher(monkeypatch)
    jobs = run.planned_jobs(tmp_path / 'data', tmp_path / 'results')
    assert len(jobs) == 301
    assert len({j['id'] for j in jobs}) == 301
    assert sum(j['kind'] == 'training' for j in jobs) == 12
    assert sum(j['kind'] == 'inference' for j in jobs) == 288
    t = tracker_module.Tracker(tmp_path / 'progress.json', jobs)
    training = 'fold-0/target_lm_trait/training'
    t.start(training)
    t.finish(training, 'failed', 'fixture error')
    dependents = [j['id'] for j in jobs if j['id'].startswith('fold-0/target_lm_trait/inference/')]
    t.block(dependents, 'training failed')
    assert t.snapshot()['counts']['blocked'] == 24
    text = tracker_module.render(t.snapshot(), pattern='fold-0/target_lm_trait')
    assert 'fixture error' in text and 'without_source/twitter_to_quora' in text
    assert 'GPU' not in text


def test_subprocess_progress_and_failure_are_persisted(tmp_path, monkeypatch):
    import subprocess

    run = launcher(monkeypatch)
    t = tracker_module.Tracker(tmp_path / 'progress.json', [{'id': 'synthetic', 'kind': 'inference'}])
    program = "print(" + repr(PREFIX + json.dumps({'phase': 'inference', 'completed': 4, 'total': 8, 'unit': 'samples'})) + ", flush=True); raise SystemExit(3)"
    with pytest.raises(subprocess.CalledProcessError):
        run.call([sys.executable, '-c', program], {}, tmp_path / 'log.txt', t, 'synthetic')
    row = json.loads(t.path.read_text())['jobs'][0]
    assert row['status'] == 'failed' and row['completed'] == 4
    assert row['error'] and row['log'] == str(tmp_path / 'log.txt')
    assert PREFIX in (tmp_path / 'log.txt').read_text()


def test_interrupted_child_cancels_launch_instead_of_starting_more_jobs(tmp_path, monkeypatch):
    run = launcher(monkeypatch)
    t = tracker_module.Tracker(tmp_path / 'progress.json', [{'id': 'synthetic', 'kind': 'training'}])
    program = 'import os, signal; os.kill(os.getpid(), signal.SIGINT)'
    with pytest.raises(KeyboardInterrupt):
        run.call([sys.executable, '-c', program], {}, tmp_path / 'interrupted.log', t, 'synthetic')
    assert t.snapshot()['jobs'][0]['status'] == 'interrupted'
    assert not run._PROCESSES
    with pytest.raises(KeyboardInterrupt):
        run.call([sys.executable, '-c', 'print("should not run")'], {}, tmp_path / 'next.log')
    assert not (tmp_path / 'next.log').exists()


def test_progress_events_are_opt_in(monkeypatch, capsys):
    monkeypatch.delenv('HARNESS_PROGRESS', raising=False)
    emit_progress('inference', 1, 4)
    assert not capsys.readouterr().out
    monkeypatch.setenv('HARNESS_PROGRESS', '1')
    emit_progress('inference', 1, 4)
    assert json.loads(capsys.readouterr().out.removeprefix(PREFIX))['completed'] == 1


def test_running_job_does_not_display_previous_attempt_error():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / 'scripts/audience_cv/tracker.py'
    spec = importlib.util.spec_from_file_location('tracker_stale_error', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    snapshot = dict(eta_note='', counts={'running': 1}, started_at=0, updated_at=1, elapsed_seconds=1, jobs=[dict(
        id='test', kind='inference', status='running', phase='inference',
        error='OLD ERROR', elapsed_seconds=1)])
    assert 'OLD ERROR' not in module.render(snapshot, all_jobs=True)
