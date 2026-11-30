"""Prepare and train target_lm independently; no retrieval and no inference."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sqlite3
from pathlib import Path

from build import DATA, ROOT, cell_id, sha, write
from run import (
    audit,
    call,
    check_model_cache,
    environment,
    install_interrupt_handlers,
    train_command,
)
from tracker import Tracker

from transfer_eval.data.build_training import TARGET_LM_PROMPT, render_budgeted_prompt

DEFAULT_RUN = ROOT / 'runs/audience-cv-75k-target-lm/results'


def prepare_fold(data, prepared, fold, manifest, tokenizer, tracker):
    """Preserve the full-grid target eligibility without computing nearest sources."""
    identity = dict(corpus_sha256=manifest['files']['corpus.sqlite3'],
                    split=manifest['folds'][fold], prompt_template=TARGET_LM_PROMPT,
                    prompt_budget=2048, completion_budget=256)
    base = prepared / f'fold-{fold}' / 'training'
    marker = base / 'manifest.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['identity'] != identity:
            raise RuntimeError('Prepared target_lm identity changed')
        for name, digest in saved['files'].items():
            if sha(base / name) != digest:
                raise RuntimeError(f'Prepared file changed: {base / name}')
        return
    if base.exists():
        raise RuntimeError(f'Incomplete preparation at {base}; use a new --run directory')
    base.mkdir(parents=True)
    counts = dict(train=0, dev=0)
    job = f'fold-{fold}/target_lm/preparation'
    tracker.start(job)
    audiences = manifest['folds'][fold]['train']
    marks = ','.join('?' for _ in audiences)
    with sqlite3.connect(f"{(data / 'corpus.sqlite3').resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        # Exactly the same eligible targets as the full-grid builder: another
        # platform with an annotated optimization source in this audience/topic.
        query = f'''SELECT t.* FROM posts t WHERE t.audience IN ({marks})
            AND EXISTS (SELECT 1 FROM posts s WHERE s.audience=t.audience
            AND s.topic=t.topic AND s.platform!=t.platform
            AND s.partition='train' AND s.aspects IS NOT NULL)
            ORDER BY t.audience,t.topic,t.post_id'''
        total = sum(i['count'] for i in manifest['counts'] if i['audience'] in audiences)
        handles = {part: (base / f'target_lm.{part}.jsonl').open('w') for part in counts}
        try:
            for target in db.execute(query, audiences):
                prompt = render_budgeted_prompt(tokenizer, 2048, room=target['room'], topic=target['topic'],
                    domain=target['domain'], target_platform=target['platform'], attribute_origin='source')
                record = dict(post_id=target['post_id'], cell_id=cell_id(target['room'], target['topic']),
                    room=target['room'], topic=target['topic'], domain=target['domain'],
                    platform=target['platform'], split='train', prompt=prompt, completion=target['text'],
                    source_post_id=None, source_platform=None, conditioning_origin='source_post')
                handles[target['partition']].write(json.dumps(record, sort_keys=True, ensure_ascii=False) + '\n')
                counts[target['partition']] += 1
                completed = sum(counts.values())
                if completed % 4096 == 0:
                    tracker.update(job, dict(phase='writing target-only examples', completed=completed,
                                            total=total, unit='posts'))
        finally:
            for handle in handles.values():
                handle.close()
    if not all(counts.values()):
        raise RuntimeError('Empty training or validation pool')
    write(marker, dict(identity=identity, prompt_template=TARGET_LM_PROMPT,
                       selection={'source': 'train'}, counts=counts,
                       files={f.name: sha(f) for f in base.glob('*.jsonl')}))
    tracker.finish(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Prepare and launch training')
    parser.add_argument('--prepare', action='store_true', help='Prepare inputs only')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--gpus', default='0,1,2', help='One physical GPU ID or UUID per fold')
    args = parser.parse_args()
    data, run = args.data.resolve(), args.run.resolve()
    prepared = run.parent / 'data'
    if not args.execute and not args.prepare:
        import shlex
        for fold in range(3):
            print(shlex.join(train_command(prepared, run, f'fold-{fold}', 'target_lm')))
        print('Dry run only. --execute prepares target-only inputs and trains three folds; no inference.')
        return
    if args.execute:
        check_model_cache()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('GPUs unavailable here; launch from the GPU host')
    manifest = audit(data)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', local_files_only=True)
    gpu_ids = args.gpus.split(',')
    if args.execute and (len(gpu_ids) != 3 or len(set(gpu_ids)) != 3):
        parser.error('--gpus requires three distinct GPU IDs, one per fold')
    jobs = [dict(id=f'fold-{f}/target_lm/{kind}', kind=kind, fold=f'fold-{f}', variant='target_lm')
            for f in range(3) for kind in ('preparation', 'training')]
    tracker = Tracker(run / 'progress.json', jobs)
    write(run / 'launch.json', dict(data_manifest_sha256=sha(data / 'manifest.json'),
                                   corpus_sha256=manifest['files']['corpus.sqlite3'], gpus=gpu_ids,
                                   training_only=True, independent_run=True))
    futures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        for fold in range(3):
            prepare_fold(data, prepared, fold, manifest, tokenizer, tracker)
            if args.execute:
                env = environment(gpu_ids[fold])
                env['HARNESS_PROGRESS'] = '1'
                futures.append(executor.submit(call,
                    train_command(prepared, run, f'fold-{fold}', 'target_lm'), env,
                    run / 'logs' / f'fold-{fold}-target_lm.log', tracker,
                    f'fold-{fold}/target_lm/training'))
        for future in futures:
            future.result()
    print(f'Target-only preparation/training complete. Progress: {run / "progress.json"}')


if __name__ == '__main__':
    install_interrupt_handlers()
    main()
