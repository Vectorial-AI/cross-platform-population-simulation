"""Score saved audience-CV outputs only, preserving historical cosine/TRM space."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from build import DATA, PLATFORMS, ROOT, cell_id, sha, slug, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/audience-cv-75k/results')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--variants', nargs='+', default=['target_lm', 'target_lm_paired', 'target_lm_aspect'])
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--worker-count', type=int, default=1)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args()
    import numpy as np
    import torch

    from transfer_eval.data.schema import TransferOutput, TransferTask
    from transfer_eval.features.embeddings import fit_embedding_space
    from transfer_eval.metrics.base import bootstrap_ci
    from transfer_eval.metrics.trm import MIN_POOL, trm_permutation_test
    from transfer_eval.transfer import Corpus
    from transfer_eval.transfer.baselines import (
        IdentityTransfer,
        ShuffleControlTransfer,
        TargetSampleTransfer,
    )

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError('GPU scoring requested but CUDA is unavailable')
    torch.set_num_threads(args.threads)
    seed = 20260722
    manifest = json.loads((args.data / 'manifest.json').read_text())
    rooms = {slug(a) for a in manifest['folds'][args.fold]['test']}
    db = sqlite3.connect(f'{(args.data / "corpus.sqlite3").resolve().as_uri()}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    posts = [dict(r) for r in db.execute('SELECT * FROM posts ORDER BY post_id') if r['room'] in rooms]
    by_cell = defaultdict(lambda: defaultdict(list))
    texts = {}
    for p in posts:
        by_cell[cell_id(p['room'], p['topic'])][p['platform']].append(p['post_id'])
        texts[p['post_id']] = p['text']
    names = [f'loreft_{v}_{c}' for v in args.variants
             for c in ('without_source', 'with_source')]
    output = args.output_dir or args.run / f'fold-{args.fold}/scores'
    output.mkdir(parents=True, exist_ok=True)
    expected_space = dict(backend='sentence-transformers', model='google/embeddinggemma-300m',
                          dim=512, prompt='Clustering', slug='embeddinggemma-300m-d512')
    space = fit_embedding_space([], backend='sentence-transformers', dim=512,
        model_name=expected_space['model'], prompt_name='Clustering', batch_size=32)
    if space.describe() != expected_space:
        raise RuntimeError(f'Unexpected embedding settings: {space.describe()}')
    embedding_cache = sqlite3.connect(output / 'embeddings.embeddinggemma-300m-d512.sqlite3')
    embedding_cache.execute('CREATE TABLE IF NOT EXISTS embeddings(text TEXT PRIMARY KEY, vector BLOB)')
    original_transform = space.transform
    def transform(batch):
        found = {}
        missing = []
        for text in dict.fromkeys(batch):
            row = embedding_cache.execute('SELECT vector FROM embeddings WHERE text=?', (text,)).fetchone()
            if row:
                found[text] = np.frombuffer(row[0], dtype=np.float32)
            else:
                missing.append(text)
        for start in range(0, len(missing), 512):
            chunk = missing[start:start + 512]
            vectors = original_transform(chunk)
            for text, vector in zip(chunk, vectors, strict=True):
                found[text] = vector
                embedding_cache.execute('INSERT INTO embeddings VALUES(?,?)', (text, vector.tobytes()))
            embedding_cache.commit()
            print(f'Embedded {start + len(chunk)}/{len(missing)} new texts', flush=True)
        return np.vstack([found[t] for t in batch])
    space.transform = transform
    from transfer_eval.data.schema import PostRecord
    corpus = Corpus([PostRecord(post_id=p['post_id'], cell_id=cell_id(p['room'],p['topic']),
        room=p['room'], topic=p['topic'], platform=p['platform'], domain=p['domain'], text=p['text'], split='test') for p in posts])
    all_scores = defaultdict(dict)
    input_hashes = {}
    direction_index = -1
    for sp in PLATFORMS:
        for tp in PLATFORMS:
            if sp == tp:
                continue
            direction_index += 1
            if direction_index % args.worker_count != args.worker_index:
                continue
            direction = f'{sp}_to_{tp}'
            directory = args.run / f'fold-{args.fold}' / direction
            tasks = []
            for p in sorted(posts, key=lambda p: (p['room'], p['topic'], p['post_id'])):
                cid = cell_id(p['room'], p['topic'])
                refs = by_cell[cid][tp]
                if p['platform'] == sp and refs:
                    tasks.append(TransferTask(task_id=f'{direction}::{p["post_id"]}', cell_id=cid,
                        room=p['room'], topic=p['topic'], domain=p['domain'], split='test',
                        source_platform=sp, target_platform=tp, source_post_id=p['post_id'],
                        source_text=p['text'], target_reference_ids=refs, exemplar_ids=[], heldout_cell=True))
            sources = {t.task_id: t.source_text for t in tasks}
            files = [directory / f'outputs.{n}.test.jsonl' for n in names]
            hashes = {str(p): sha(p) for p in files}
            identity = dict(inputs=hashes, data_manifest_sha256=sha(args.data/'manifest.json'),
                            embedding_space=expected_space, seed=seed, min_pool=MIN_POOL)
            report_path = output / f'{direction}.embeddinggemma-300m-d512.json'
            if report_path.exists():
                old = json.loads(report_path.read_text())
                if old['identity'] != identity:
                    raise RuntimeError(f'Scoring inputs changed: {report_path}')
                results = old['per_cell']
            else:
                results = {}
                for name, path in zip(names, files, strict=True):
                    state = json.loads((directory / f'state.{name}.json').read_text())
                    if not state['complete'] or state['bytes'] != path.stat().st_size:
                        raise RuntimeError(f'Incomplete output: {path}')
                    outputs = [TransferOutput.model_validate_json(line) for line in path.open()]
                    if Counter(o.task_id for o in outputs) != Counter({t.task_id:4 for t in tasks}):
                        raise RuntimeError(f'Output task coverage mismatch: {path}')
                    results[name] = score(outputs, sources, by_cell, texts, tp, space, MIN_POOL, trm_permutation_test)
                    print(f'Scored {direction}/{name}', flush=True)
                for fn in (IdentityTransfer(), TargetSampleTransfer(seed=seed,n_samples=4), ShuffleControlTransfer(seed=seed,n_samples=4)):
                    results[fn.name] = score(fn.run(tasks, corpus), sources, by_cell, texts, tp, space, MIN_POOL, trm_permutation_test)
                write(report_path, dict(identity=identity, per_cell=results))
            input_hashes.update(hashes)
            for name, cells in results.items():
                all_scores[name].update({f'{direction}::{cid}': vals for cid,vals in cells.items()})
            space._cache.clear()
            print(f'Completed direction {direction}', flush=True)
    common = set.intersection(*[{cid for cid,v in all_scores[n].items() if np.isfinite(v['source_cosine']) and np.isfinite(v['target_trm'])} for n in names])
    table = {}
    for name, cells in all_scores.items():
        table[name] = {}
        for metric in ('source_cosine','target_trm'):
            values = [cells[c][metric] for c in sorted(common) if c in cells and np.isfinite(cells[c][metric])]
            mean,lo,hi = bootstrap_ci(values, n_boot=500, seed=seed)
            table[name][metric] = dict(mean=mean,ci_low=lo,ci_high=hi,n_cells=len(values))
    report = dict(embedding_space=expected_space, fold=args.fold, split='test', table=table,
        common_cells=sorted(common), per_cell=all_scores, input_sha256=input_hashes,
        notes=dict(pairwise_distance='cosine', bootstrap_unit='audience-topic-direction cell',n_bootstrap=500,
                   seed=seed, min_pool=MIN_POOL, permutation_pvalues_computed=False,
                   failures='All rows counted; nonempty texts enter cosine and TRM pools, matching harness metrics',
                   aggregation='Unweighted mean over the same finite cells for all selected system columns'))
    write(output/'report.test.embeddinggemma-300m-d512.json',report)
    plot(report, output)
    print(json.dumps(table,indent=2),flush=True)


def score(outputs, sources, by_cell, texts, tp, space, minimum, trm):
    import numpy as np
    groups = defaultdict(list)
    for o in outputs:
        groups[o.cell_id].append(o)
    nonempty = list(dict.fromkeys(o.output_text for o in outputs if o.output_text.strip()))
    if nonempty:
        space.encode(nonempty)
    result = {}
    for cid, rows in groups.items():
        good = [o for o in rows if o.output_text.strip()]
        refs = [texts[p] for p in by_cell[cid][tp]]
        sims = []
        if good:
            g = space.encode([o.output_text for o in good])
            s = space.encode([sources[o.task_id] for o in good])
            sims = np.sum(g*s,axis=1)
        value = float('nan')
        if len(good)>=minimum and len(refs)>=minimum:
            value = trm(g,space.encode(refs),n_permutations=0)[0]
        result[cid] = dict(source_cosine=float(np.mean(sims)) if len(sims) else float('nan'),
                           target_trm=value,n_rows=len(rows),n_nonempty=len(good),n_references=len(refs),
                           failure_rate=sum(o.meta.get('ok') is False for o in rows)/len(rows))
    return result


def plot(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,7))
    for name,metrics in report['table'].items():
        x,y=metrics['source_cosine'],metrics['target_trm']
        ax.errorbar(x['mean'],y['mean'],xerr=[[x['mean']-x['ci_low']],[x['ci_high']-x['mean']]],
            yerr=[[y['mean']-y['ci_low']],[y['ci_high']-y['mean']]],fmt='o',label=name)
    ax.set(xlabel='Source cosine similarity (higher is better)',ylabel='Target TRM (lower is better)',
           title=f'Fold 0 · EmbeddingGemma-300m, 512d · {len(report["common_cells"])} common cells')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'source-cosine-vs-target-trm.png',dpi=180)
    fig.savefig(output/'source-cosine-vs-target-trm.svg')
    plt.close(fig)


if __name__=='__main__':
    main()
