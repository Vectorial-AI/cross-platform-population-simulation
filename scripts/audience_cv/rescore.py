"""Rescore saved audience-CV outputs against subset or full-corpus reference pools.

The generated outputs, source tasks, metrics, and embedding space are those of
``score.py``; only the reference pools change. ``--pool subset`` reproduces the
original report and exists to verify that this script is equivalent to it.
``--pool full`` draws each cell's references from every post the original index
retained (the 75,000-post subset is a sample of those), capped at the harness's
256-reference limit by its deterministic hash.

    .venv/bin/python scripts/audience_cv/rescore.py --pool subset --out DIR
    .venv/bin/python scripts/audience_cv/rescore.py --pool full --out DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import PLATFORMS, ROOT, cell_id, sha, slug, write  # noqa: E402
from score import score as score_cells  # noqa: E402

SEED = 20260722
RUN = ROOT / 'runs/audience-cv-75k'  # holds data/ and results/ of the audience-CV run; override with --run-root
SOURCE = ROOT / 'data_v4'
SPACE = dict(backend='sentence-transformers', model='google/embeddinggemma-300m',
             dim=512, prompt='Clustering', slug='embeddinggemma-300m-d512')
VARIANTS = ('target_lm', 'target_lm_paired', 'target_lm_aspect', 'target_lm_trait')
NAMES = [f'loreft_{v}_{c}' for v in VARIANTS for c in ('without_source', 'with_source')]


def full_pool(source, rooms):
    """Replay the original index scan: same filters, same first-wins global dedup."""
    audiences = sorted(json.loads(f.read_text())['audience']
                       for f in (source / 'aspects_v4/by_audience').glob('*.json'))
    csv.field_size_limit(sys.maxsize)
    seen_ids, seen_hashes, kept = set(), set(), []
    retained = 0
    with (source / 'final_dataset_v4.csv').open(encoding='utf-8-sig', newline='') as f:
        for raw in csv.DictReader(f):
            audience, platform = raw['audience_type'].strip(), raw['platform'].strip().lower()
            pid, topic, text = raw['post_id'].strip(), raw['canonical_topic'].strip(), html.unescape(raw['post_text'])
            if audience not in audiences or platform not in PLATFORMS or not pid or not topic or not text.strip():
                continue
            normalized = hashlib.sha256(' '.join(text.split()).encode()).digest()
            # INSERT OR IGNORE against PRIMARY KEY(post_id) and UNIQUE(text_hash).
            if pid in seen_ids or normalized in seen_hashes:
                continue
            seen_ids.add(pid)
            seen_hashes.add(normalized)
            retained += 1
            if slug(audience) in rooms:
                kept.append(dict(post_id=pid, room=slug(audience), topic=topic, domain=raw['domain'],
                                 platform=platform, text=text))
    return kept, retained


def capped(ids, texts, cid):
    from transfer_eval.metrics.trm import _bounded_reference_pool
    by_text = {texts[p]: p for p in ids}
    return [by_text[t] for t in _bounded_reference_pool([texts[p] for p in ids], cid, SEED)]


def embed_worker(shard, out):
    from transfer_eval.features.embeddings import fit_embedding_space
    texts = json.loads(Path(shard).read_text())
    space = fit_embedding_space([], backend='sentence-transformers', dim=512,
                                model_name=SPACE['model'], prompt_name='Clustering', batch_size=32)
    assert space.describe() == SPACE
    vectors = [space.transform(texts[i:i + 2048]) for i in range(0, len(texts), 2048)]
    np.save(out, np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 512), np.float32))


class Lookup:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts):
        return np.vstack([self.vectors[t] for t in texts])


_STATE = {}


def score_direction(direction):
    from transfer_eval.data.schema import TransferOutput
    from transfer_eval.metrics.trm import MIN_POOL, trm_permutation_test
    tasks, outputs, refs, texts, tp = (_STATE['tasks'][direction], _STATE['outputs'][direction],
                                       _STATE['refs'], _STATE['texts'], direction.split('_to_')[1])
    sources = {t.task_id: t.source_text for t in tasks}
    space = Lookup(_STATE['vectors'])
    results = {}
    for name, rows in outputs.items():
        rows = [TransferOutput.model_validate(r) for r in rows]
        results[name] = score_cells(rows, sources, refs, texts, tp, space, MIN_POOL, trm_permutation_test)
    return direction, results


def table_for(scores, common):
    from transfer_eval.metrics.base import bootstrap_ci
    table = {}
    for name, cells in scores.items():
        table[name] = {}
        for metric in ('source_cosine', 'target_trm'):
            values = [cells[c][metric] for c in sorted(common) if c in cells and np.isfinite(cells[c][metric])]
            mean, lo, hi = bootstrap_ci(values, n_boot=500, seed=SEED)
            table[name][metric] = dict(mean=mean, ci_low=lo, ci_high=hi, n_cells=len(values))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', choices=('subset', 'full'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--run-root', type=Path, default=RUN, help='Directory holding the run\'s data/ and results/')
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--reuse', type=Path, help='Directory of embed-*.json/.npy shards from an earlier run')
    args = parser.parse_args()
    from transfer_eval.data.schema import PostRecord, TransferOutput, TransferTask
    from transfer_eval.transfer import Corpus
    from transfer_eval.transfer.baselines import (
        IdentityTransfer,
        ShuffleControlTransfer,
        TargetSampleTransfer,
    )

    data, results_dir = args.run_root / 'data', args.run_root / 'results' / f'fold-{args.fold}'
    manifest = json.loads((data / 'manifest.json').read_text())
    if sha(data / 'manifest.json') != json.loads((args.run_root / 'results/launch.json').read_text())['data_manifest_sha256']:
        raise RuntimeError('Data manifest does not match the launch record')
    rooms = {slug(a) for a in manifest['folds'][args.fold]['test']}
    db = sqlite3.connect(f'{(data / "corpus.sqlite3").resolve().as_uri()}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    subset = [dict(r) for r in db.execute('SELECT * FROM posts ORDER BY post_id') if r['room'] in rooms]
    by_subset = defaultdict(lambda: defaultdict(list))
    texts = {}
    for p in subset:
        by_subset[cell_id(p['room'], p['topic'])][p['platform']].append(p['post_id'])
        texts[p['post_id']] = p['text']
    args.out.mkdir(parents=True, exist_ok=True)
    identity = dict(pool=args.pool, fold=args.fold, seed=SEED, embedding_space=SPACE,
                    data_manifest_sha256=sha(data / 'manifest.json'))

    if args.pool == 'subset':
        ref_ids = by_subset
    else:
        csv_sha = sha(SOURCE / 'final_dataset_v4.csv')
        if csv_sha not in manifest['source_sha256'].values():
            raise RuntimeError('Local dataset differs from the one the run indexed')
        pool_file = args.out / 'full-pool.jsonl'
        if not pool_file.exists():
            kept, retained = full_pool(SOURCE, rooms)
            if retained != manifest['source_retained_posts']:
                raise RuntimeError(f'Replayed index retains {retained}, run retained {manifest["source_retained_posts"]}')
            with pool_file.open('w') as f:
                for p in sorted(kept, key=lambda p: p['post_id']):
                    f.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + '\n')
            write(args.out / 'full-pool.meta.json', dict(retained=retained, test_room_posts=len(kept), csv_sha256=csv_sha))
        full = [json.loads(line) for line in pool_file.open()]
        full_texts = {p['post_id']: p['text'] for p in full}
        missing = [p['post_id'] for p in subset if full_texts.get(p['post_id']) != p['text']]
        if missing:
            raise RuntimeError(f'{len(missing)} subset posts absent from or different in the full pool')
        texts.update(full_texts)
        ref_ids = defaultdict(lambda: defaultdict(list))
        for p in full:
            ref_ids[cell_id(p['room'], p['topic'])][p['platform']].append(p['post_id'])
        identity.update(csv_sha256=csv_sha, reference_policy='all retained target-platform posts of the test '
                        'audience in the cell, capped at 256 by the harness hash')
    # TRM sees the capped pool; target_sample draws from the uncapped pool, as in the harness.
    refs = defaultdict(dict)
    for cid, by_platform in ref_ids.items():
        for platform, ids in by_platform.items():
            refs[cid][platform] = capped(sorted(ids), texts, cid)
    corpus = Corpus([PostRecord(post_id=pid, cell_id='', room='', topic='', platform='', domain='',
                                text=text, split='test') for pid, text in texts.items()])

    tasks_by, outputs_by, needed, hashes = {}, {}, set(), {}
    for sp in PLATFORMS:
        for tp in PLATFORMS:
            if sp == tp:
                continue
            direction = f'{sp}_to_{tp}'
            directory = results_dir / direction
            tasks = []
            for p in sorted(subset, key=lambda p: (p['room'], p['topic'], p['post_id'])):
                cid = cell_id(p['room'], p['topic'])
                # Task eligibility is unchanged: it is what the saved outputs were generated for.
                if p['platform'] == sp and by_subset[cid][tp]:
                    tasks.append(TransferTask(task_id=f'{direction}::{p["post_id"]}', cell_id=cid,
                        room=p['room'], topic=p['topic'], domain=p['domain'], split='test',
                        source_platform=sp, target_platform=tp, source_post_id=p['post_id'],
                        source_text=p['text'], target_reference_ids=ref_ids[cid][tp], exemplar_ids=[],
                        heldout_cell=True))
            outputs = {}
            for name in NAMES:
                path = directory / f'outputs.{name}.test.jsonl'
                state = json.loads((directory / f'state.{name}.json').read_text())
                if not state['complete'] or state['bytes'] != path.stat().st_size:
                    raise RuntimeError(f'Incomplete output: {path}')
                rows = [TransferOutput.model_validate_json(line) for line in path.open()]
                if Counter(o.task_id for o in rows) != Counter({t.task_id: 4 for t in tasks}):
                    raise RuntimeError(f'Output task coverage mismatch: {path}')
                outputs[name] = rows
                hashes[str(path.relative_to(args.run_root))] = sha(path)
            for fn in (IdentityTransfer(), TargetSampleTransfer(seed=SEED, n_samples=4),
                       ShuffleControlTransfer(seed=SEED, n_samples=4)):
                outputs[fn.name] = fn.run(tasks, corpus)
            for rows in outputs.values():
                needed.update(o.output_text for o in rows if o.output_text.strip())
            needed.update(t.source_text for t in tasks)
            for cid in {t.cell_id for t in tasks}:
                needed.update(texts[p] for p in refs[cid][tp])
            tasks_by[direction] = tasks
            outputs_by[direction] = {n: [o.model_dump() for o in rows] for n, rows in outputs.items()}
            print(f'Loaded {direction}: {len(tasks)} tasks', flush=True)
    identity['inputs'] = hashes

    print(f'Built tasks and controls for {len(tasks_by)} directions; reading embedding cache', flush=True)
    vectors = {}
    cache = sqlite3.connect(f'{(results_dir / "scores/embeddings.embeddinggemma-300m-d512.sqlite3").as_uri()}?mode=ro', uri=True)
    # One sequential scan; per-text lookups thrash the page cache on network storage.
    for i, (text, blob) in enumerate(cache.execute('SELECT text, vector FROM embeddings'), 1):
        if text in needed:
            vectors[text] = np.frombuffer(blob, dtype=np.float32)
        if i % 100_000 == 0:
            print(f'Read {i:,} cached embeddings', flush=True)
    for shard in sorted(args.reuse.glob('embed-*.json')) if args.reuse else []:
        for text, vector in zip(json.loads(shard.read_text()), np.load(shard.with_suffix('.npy')), strict=True):
            if text in needed and text not in vectors:
                vectors[text] = vector
    todo = sorted(needed - vectors.keys())
    print(f'{len(needed)} texts needed; {len(vectors)} cached; {len(todo)} to embed', flush=True)
    if todo:
        gpus = args.gpus.split(',')
        shards = [todo[i::len(gpus)] for i in range(len(gpus))]
        procs = []
        for gpu, shard in zip(gpus, shards, strict=True):
            (args.out / f'embed-{gpu}.json').write_text(json.dumps(shard, ensure_ascii=False))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                       **({'HF_HOME': os.environ['HF_HOME']} if 'HF_HOME' in os.environ else {}))
            log = (args.out / f'embed-{gpu}.log').open('w')
            procs.append(subprocess.Popen([sys.executable, '-c',
                f'import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); '
                f'from rescore import embed_worker; embed_worker({str(args.out / f"embed-{gpu}.json")!r}, '
                f'{str(args.out / f"embed-{gpu}.npy")!r})'], env=env, stdout=log, stderr=subprocess.STDOUT))
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError('An embedding worker failed; see embed-*.log')
        for gpu, shard in zip(gpus, shards, strict=True):
            for text, vector in zip(shard, np.load(args.out / f'embed-{gpu}.npy'), strict=True):
                vectors[text] = vector

    _STATE.update(tasks=tasks_by, outputs=outputs_by, refs=refs, texts=texts, vectors=vectors)
    scores = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for direction, results in pool.map(score_direction, sorted(tasks_by)):
            for name, cells in results.items():
                scores[name].update({f'{direction}::{cid}': v for cid, v in cells.items()})
            print(f'Scored {direction}', flush=True)
    finite = [{c for c, v in scores[n].items() if np.isfinite(v['source_cosine']) and np.isfinite(v['target_trm'])}
              for n in NAMES]
    common = set.intersection(*finite)
    by_direction = {d: table_for(scores, {c for c in common if c.startswith(d + '::')}) for d in sorted(tasks_by)}
    write(args.out / 'report.test.embeddinggemma-300m-d512.json', dict(
        identity=identity, embedding_space=SPACE, fold=args.fold, split='test',
        table=table_for(scores, common), by_direction=by_direction, common_cells=sorted(common),
        per_cell=scores, notes=dict(pairwise_distance='cosine', bootstrap_unit='audience-topic-direction cell',
            n_bootstrap=500, seed=SEED, permutation_pvalues_computed=False,
            aggregation='Unweighted mean over the same finite cells for all eight system columns')))
    print('COMPLETE', args.out, flush=True)


if __name__ == '__main__':
    main()
