"""Stream every eligible held-out source through one LoReFT condition/direction."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path

from build import DATA, PLATFORMS, ROOT, VARIANTS, cell_id, sha, slug, write

from transfer_eval.progress import emit_progress


def mode(variant, with_source):
    if variant == 'target_lm_aspect':
        return 'source_aspect_text' if with_source else 'source_aspect'
    if variant == 'target_lm_trait':
        return 'source_trait_text' if with_source else 'source_trait'
    return 'source' if with_source else 'source_free'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--run', type=Path, default=ROOT / 'runs/audience-cv/results')
    p.add_argument('--fold', type=int, choices=range(3), required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--source', choices=PLATFORMS, required=True)
    p.add_argument('--target', choices=PLATFORMS, required=True)
    p.add_argument('--with-source', action='store_true')
    p.add_argument('--chunk-size', type=int, default=256)
    p.add_argument('--batch-size', default='auto', help='Generation batch or auto-calibration')
    args = p.parse_args()
    if args.source == args.target or args.chunk_size < 1:
        p.error('Distinct source/target platforms and positive chunk size are required')
    from transfer_eval.data.schema import TransferTask
    from transfer_eval.transfer import Corpus
    from transfer_eval.transfer.loreft import LoreftTransfer
    manifest = json.loads((args.data / 'manifest.json').read_text())
    expected = next(d['tasks'] for d in manifest['inventory'][args.fold]['directions'] if d['source'] == args.source and d['target'] == args.target)
    emit_progress("loading inference inputs")
    rooms = [slug(a) for a in manifest['folds'][args.fold]['test']]
    marks = ','.join('?' for _ in rooms)
    label = f'loreft_{args.variant}_' + ('with_source' if args.with_source else 'without_source')
    directory = args.run / f'fold-{args.fold}' / f'{args.source}_to_{args.target}'
    directory.mkdir(parents=True, exist_ok=True)
    output_file = directory / f'outputs.{label}.test.jsonl'
    state_file = directory / f'state.{label}.json'
    adapter = args.run / f'fold-{args.fold}/checkpoints/{args.variant}/best'
    identity = dict(data_manifest_sha256=sha(args.data / 'manifest.json'), adapter_sha256={name: sha(adapter / name) for name in ('adapter.pt', 'adapter_config.json', 'training_config.json')}, fold=args.fold, source=args.source, target=args.target, variant=args.variant, with_source=args.with_source, n_samples=4, chunk_size=args.chunk_size, batch_size=args.batch_size)
    state = dict(identity=identity, last_key=['', '', ''], bytes=0, tasks=0, rows=0, complete=False)
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state['identity'] != identity:
            raise RuntimeError('Resume identity changed; use a new run directory')
        if state['complete']:
            if not output_file.exists() or output_file.stat().st_size != state['bytes']:
                raise RuntimeError('Completed output file changed')
            print(f'Already complete: {output_file}')
            emit_progress("inference", expected * 4, expected * 4, "samples", resumed=True)
            return
    elif output_file.exists():
        raise RuntimeError('Output exists without a resume state; preserve it and use a new run directory')
    os.environ['HARNESS_PROMPT_TOKEN_BUDGET'] = '2048'
    emit_progress("loading model and adapter")
    fn = LoreftTransfer(adapter_dir=adapter, n_samples=4, batch_size=1, max_new_tokens=256, temperature=1.0, top_p=.95, four_bit=True, seed=17, name=label, inference_mode=mode(args.variant, args.with_source), aspect_profile_file=args.data / 'corpus.sqlite3', trait_profile_file=args.data / 'source_traits.json')
    fn._load()
    if args.batch_size == 'auto' and state.get('generation_batch_size'):
        fn.batch_size = state['generation_batch_size']
    elif args.batch_size == 'auto':
        import torch

        from transfer_eval.methods.loreft.batching import tune_batches
        model, tokenizer = fn._load()
        emit_progress('calibrating inference batches')
        def probe(size):
            ids = torch.full((size, 2048), tokenizer.eos_token_id, dtype=torch.long, device=model.device)
            with torch.no_grad():
                model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    intervention_prompt_lengths=[2048] * size, do_sample=False,
                    min_new_tokens=256, max_new_tokens=256, pad_token_id=tokenizer.pad_token_id)
        device = torch.device(model.device)
        gpu = str(torch.cuda.get_device_properties(device).uuid)
        calibration_file = adapter.parent / f'inference-batches.{gpu}.json'
        cached = json.loads(calibration_file.read_text()) if calibration_file.exists() else None
        free, _ = torch.cuda.mem_get_info(device)
        reusable = False
        if cached and cached.get('prompt_tokens') == 2048 and cached.get('generation_tokens') == 256:
            selected = next(r for r in cached['measurements'] if r['batch_size'] == cached['batch_size'])
            reusable = selected['peak_bytes'] - selected['baseline_bytes'] <= .85 * free
        if reusable:
            fn.batch_size, measured = cached['batch_size'], cached['measurements']
        else:
            fn.batch_size, measured = tune_batches(probe, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], device)
            write(calibration_file, dict(batch_size=fn.batch_size, measurements=measured,
                                        prompt_tokens=2048, generation_tokens=256))
        write(directory / f'batch-calibration.{label}.json', dict(batch_size=fn.batch_size, measurements=measured))
    else:
        fn.batch_size = int(args.batch_size)
        if fn.batch_size < 1:
            p.error('--batch-size must be positive or auto')
    if state.get('generation_batch_size', fn.batch_size) != fn.batch_size:
        raise RuntimeError('Generation batch size changed on resume; use a new run directory')
    state['generation_batch_size'] = fn.batch_size
    if not state_file.exists():
        write(state_file, state)
    initial_rows = state['rows']
    last_progress = time.monotonic()

    def report_progress(done, total):
        nonlocal last_progress
        now = time.monotonic()
        if done == total or now - last_progress >= 2:
            emit_progress("inference", state['rows'] + done, expected * 4, "samples", resumed_samples=initial_rows)
            last_progress = now

    fn.progress_callback = report_progress
    db = sqlite3.connect(f"{(args.data / 'corpus.sqlite3').resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    cursor = db.execute(f'''SELECT s.* FROM posts s WHERE s.room IN ({marks})
        AND s.platform=? AND (s.room,s.topic,s.post_id)>(?,?,?)
        AND EXISTS(SELECT 1 FROM posts t WHERE t.room=s.room AND t.topic=s.topic AND t.platform=?)
        ORDER BY s.room,s.topic,s.post_id''', (*rooms, args.source, *state['last_key'], args.target))
    cached_cell, references = None, []
    emit_progress("inference", state['rows'], expected * 4, "samples", resumed_samples=initial_rows)
    with output_file.open('r+b' if output_file.exists() else 'w+b') as stream:
        stream.truncate(state['bytes'])
        stream.seek(state['bytes'])
        while source_posts := cursor.fetchmany(args.chunk_size):
            tasks = []
            for source in source_posts:
                cell = (source['room'], source['topic'])
                if cached_cell != cell:
                    references = [r[0] for r in db.execute('SELECT post_id FROM posts WHERE room=? AND topic=? AND platform=? ORDER BY post_id', (*cell, args.target))]
                    cached_cell = cell
                tasks.append(TransferTask(task_id=f"{args.source}_to_{args.target}::{source['post_id']}", cell_id=cell_id(source['room'], source['topic']), room=source['room'], topic=source['topic'], domain=source['domain'], split='test', source_platform=args.source, target_platform=args.target, source_post_id=source['post_id'], source_text=source['text'], target_reference_ids=references, exemplar_ids=[], heldout_cell=True))
            outputs = fn.run(tasks, Corpus([]))
            if Counter(o.task_id for o in outputs) != Counter({t.task_id: 4 for t in tasks}):
                raise RuntimeError('Missing or duplicated inference sample rows')
            for output in outputs:
                stream.write((output.model_dump_json() + '\n').encode())
            stream.flush()
            os.fsync(stream.fileno())
            last = source_posts[-1]
            state.update(last_key=[last['room'], last['topic'], last['post_id']], bytes=stream.tell(), tasks=state['tasks']+len(tasks), rows=state['rows']+len(outputs))
            emit_progress("inference", state['rows'], expected * 4, "samples", resumed_samples=initial_rows)
            temporary = state_file.with_suffix('.tmp')
            write(temporary, state)
            temporary.replace(state_file)
            print(f"{label} {args.source}->{args.target}: {state['tasks']:,} tasks", flush=True)
    db.close()
    if state['tasks'] != expected or state['rows'] != expected * 4:
        raise RuntimeError('Full-corpus task count differs from frozen inventory')
    state['complete'] = True
    write(state_file, state)
    write(directory / f'transfer_fn.{label}.json', {**fn.describe(), 'full_corpus_identity': identity, 'task_count': expected})


if __name__ == '__main__':
    main()
