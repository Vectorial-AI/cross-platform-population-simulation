"""Index the full four-platform V4 corpus and materialize audience CV training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
SEED = 20261006
PLATFORMS = ('linkedin', 'reddit', 'quora', 'twitter')
VARIANTS = ('target_lm', 'target_lm_paired', 'target_lm_aspect', 'target_lm_trait')
DATA = ROOT / 'runs/audience-cv-75k/data'
POST_LIMIT = 75_000
PROMPT_BUDGET = 2048


def rank(namespace, value):
    return int.from_bytes(hashlib.blake2b(f'{SEED}:{namespace}:{value}'.encode(), digest_size=8).digest(), 'big')


def slug(value):
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def cell_id(room, topic):
    digest = hashlib.blake2b(topic.encode(), digest_size=12).hexdigest()
    return f"{room}::{slug(topic)}::{digest}"


def partition(pid):
    return 'dev' if rank('train-dev', pid) / 2**64 < .15 else 'train'


def audience_splits(audiences):
    ordered = sorted(audiences, key=lambda a: (rank('audience-fold', a), a))
    if len(ordered) != 29:
        raise ValueError(f'Expected 29 audiences, got {len(ordered)}')
    return [dict(train=sorted(set(ordered) - set(ordered[i*6:(i+1)*6])), test=sorted(ordered[i*6:(i+1)*6])) for i in range(3)]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + '\n')


def select_subset(db, limit):
    """Exact deterministic sample, balanced across audience/platform strata."""
    if limit < 1:
        raise ValueError('Post limit must be positive')
    db.execute('CREATE INDEX IF NOT EXISTS subset_strata ON posts(audience,platform)')
    groups = db.execute('SELECT audience,platform,COUNT(*) FROM posts GROUP BY audience,platform ORDER BY audience,platform').fetchall()
    if sum(n for _, _, n in groups) < limit:
        raise ValueError(f'Corpus has fewer than {limit} unique posts')
    quotas = {(a, p): 0 for a, p, _ in groups}
    capacities = {(a, p): n for a, p, n in groups}
    remaining = limit
    while remaining:
        eligible = [k for k in quotas if quotas[k] < capacities[k]]
        for key in eligible:
            if not remaining:
                break
            quotas[key] += 1
            remaining -= 1
    db.create_function('sample_rank', 1, lambda pid: f"{rank('corpus-subset', pid):016x}")
    db.execute('CREATE TEMP TABLE selected(post_id TEXT PRIMARY KEY)')
    for (audience, platform), count in quotas.items():
        db.execute('INSERT INTO selected SELECT post_id FROM posts WHERE audience=? AND platform=? ORDER BY sample_rank(post_id),post_id LIMIT ?', (audience, platform, count))
    db.execute('DELETE FROM posts WHERE post_id NOT IN (SELECT post_id FROM selected)')
    db.commit()
    return [dict(audience=a, platform=p, posts=n) for (a, p), n in quotas.items()]


def index(source, out, post_limit=POST_LIMIT):
    if (out / 'corpus.sqlite3').exists():
        raise RuntimeError('Frozen or unfinished index exists; use a new --out directory')
    out.mkdir(parents=True, exist_ok=True)
    audiences = sorted(json.loads(f.read_text())['audience'] for f in (source / 'aspects_v4/by_audience').glob('*.json'))
    folds = audience_splits(audiences)
    profiles, trait_hashes = {}, {}
    for audience in audiences:
        for platform in PLATFORMS:
            file = source / 'traits' / (slug(audience).replace('_', '-') + f'-{platform}.json')
            payload = json.loads(file.read_text())
            profiles[f'{slug(audience)}::{platform}'] = [dict(t, keywords=t['keywordTags']) for t in payload['room_traits_json']]
            trait_hashes[str(file)] = sha(file)
    write(out / 'source_traits.json', {'profiles': profiles})
    db = sqlite3.connect(out / 'corpus.sqlite3')
    db.executescript('''
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA cache_size=-262144;
        CREATE TABLE posts(post_id TEXT PRIMARY KEY, audience TEXT, room TEXT,
          topic TEXT, domain TEXT, platform TEXT, text TEXT,
          text_hash BLOB UNIQUE, partition TEXT, aspects TEXT);
    ''')
    csv.field_size_limit(sys.maxsize)
    scanned = accepted = 0
    with (source / 'final_dataset_v4.csv').open(encoding='utf-8-sig', newline='') as f:
        for raw in csv.DictReader(f):
            scanned += 1
            audience, platform = raw['audience_type'].strip(), raw['platform'].strip().lower()
            pid, topic, text = raw['post_id'].strip(), raw['canonical_topic'].strip(), html.unescape(raw['post_text'])
            if audience not in audiences or platform not in PLATFORMS or not pid or not topic or not text.strip():
                continue
            normalized = hashlib.sha256(' '.join(text.split()).encode()).digest()
            cursor = db.execute('INSERT OR IGNORE INTO posts VALUES(?,?,?,?,?,?,?,?,?,NULL)', (pid, audience, slug(audience), topic, raw['domain'], platform, text, normalized, partition(pid)))
            accepted += cursor.rowcount
            if scanned % 250000 == 0:
                db.commit()
                print(f'Corpus rows {scanned:,}; retained {accepted:,}', flush=True)
    db.commit()
    print('Joining source-post annotations', flush=True)
    annotated = 0
    with (source / 'aspects_v4/pass3_audience_attributions_v4.csv').open(newline='') as f:
        for i, raw in enumerate(csv.DictReader(f), 1):
            aspects = json.loads(raw['aspects_present'])
            labels = [{'name': a['label'], 'score': float(a['confidence'])} for a in sorted(aspects, key=lambda a: (-float(a['confidence']), a['label']))]
            cursor = db.execute('UPDATE posts SET aspects=? WHERE post_id=? AND platform=? AND audience=?', (json.dumps(labels, ensure_ascii=False, sort_keys=True), raw['post_id'], raw['platform'], raw['audience_type']))
            annotated += cursor.rowcount
            if i % 250000 == 0:
                db.commit()
                print(f'Annotation rows {i:,}', flush=True)
    source_retained = accepted
    subset_quotas = select_subset(db, post_limit)
    accepted = db.execute('SELECT COUNT(*) FROM posts').fetchone()[0]
    annotated = db.execute('SELECT COUNT(*) FROM posts WHERE aspects IS NOT NULL').fetchone()[0]
    db.executescript('''
        CREATE INDEX cell_platform ON posts(room,topic,platform,partition,post_id);
        CREATE INDEX audience_partition ON posts(audience,partition);
    ''')
    db.commit()
    counts = [dict(audience=a, platform=p, partition=s, count=n) for a,p,s,n in db.execute('SELECT audience,platform,partition,COUNT(*) FROM posts GROUP BY audience,platform,partition ORDER BY audience,platform,partition')]
    fold_inventory = []
    for i, split in enumerate(folds):
        train = set(split['train'])
        direction_counts = []
        test_rooms = [slug(a) for a in split['test']]
        marks = ','.join('?' for _ in test_rooms)
        for sp in PLATFORMS:
            for tp in PLATFORMS:
                if sp == tp:
                    continue
                n = db.execute(f'SELECT COUNT(*) FROM posts s WHERE s.room IN ({marks}) AND s.platform=? AND EXISTS(SELECT 1 FROM posts t WHERE t.room=s.room AND t.topic=s.topic AND t.platform=?)', (*test_rooms, sp, tp)).fetchone()[0]
                direction_counts.append(dict(source=sp, target=tp, tasks=n))
        fold_inventory.append(dict(fold=i, optimization_posts=sum(c['count'] for c in counts if c['audience'] in train and c['partition'] == 'train'), development_posts=sum(c['count'] for c in counts if c['audience'] in train and c['partition'] == 'dev'), test_posts=sum(c['count'] for c in counts if c['audience'] not in train), directions=direction_counts))
    db.close()
    manifest = dict(post_limit=post_limit, prompt_budget=PROMPT_BUDGET, trait_policy='full-profile-or-first-two-descriptions-per-trait-v1', source_retained_posts=source_retained, subset_quotas=subset_quotas, design='full four-platform partial audience cross-validation', seed=SEED, folds=folds, platforms=list(PLATFORMS), counts=counts, inventory=fold_inventory, never_tested=sorted(set(audiences) - {a for f in folds for a in f['test']}), corpus_rows=scanned, retained_posts=accepted, joined_annotation_rows=annotated, source_root=str(source), source_sha256={str(source / f): sha(source / f) for f in ('final_dataset_v4.csv', 'aspects_v4/pass3_audience_attributions_v4.csv')}, trait_sha256=trait_hashes, policy='All nonempty posts with audience/topic/ID; globally deduplicate IDs and normalized text; exact deterministic subset balanced across audience/platform strata, selected by post-ID hash; topic coverage is measured after sampling. Train audience posts: 85% optimization and 15% dev by post-ID hash. Test audience posts: all scoring. Training eligibility requires an annotated optimization source from another platform in the same cell. Inference eligibility requires a target reference in the same cell.', training_materialized=False, files={'corpus.sqlite3': sha(out / 'corpus.sqlite3'), 'source_traits.json': sha(out / 'source_traits.json')})
    write(out / 'manifest.json', manifest)
    print(json.dumps(fold_inventory, indent=2))


PAIRING = 'seeded-random-same-cell-v1'


def sample_source(target, by_platform):
    """Select reproducibly from sorted optimization sources in the same cell."""
    available = [p for p in PLATFORMS if p != target['platform'] and by_platform[p]]
    if not available:
        return None
    platform = available[rank('source-platform', target['post_id']) % len(available)]
    pool = by_platform[platform]
    return pool[rank('source-post', target['post_id']) % len(pool)]


def prepare_audience(out, audience, identity, tokenizer, profiles, db, report=None):
    """Cache completed audience examples once, independently of fold membership."""
    from transfer_eval.data.build_training import render_budgeted_prompt
    from transfer_eval.progress import emit_progress
    report = report or emit_progress
    base = out / 'audience-cache' / slug(audience)
    marker = base / 'manifest.json'
    if marker.exists():
        cached = json.loads(marker.read_text())
        if cached['identity'] != identity:
            raise RuntimeError(f'Audience cache identity changed: {base}')
        for name, digest in cached['files'].items():
            if sha(base / name) != digest:
                raise RuntimeError(f'Audience cache changed: {base / name}')
        return base, cached['counts']
    if base.exists():
        from datetime import datetime, timezone
        archive = out / 'abandoned-preparation' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive.mkdir(parents=True)
        base.rename(archive / base.name)
    base.mkdir(parents=True)
    files = {(v, part): (base / f'{v}.{part}.jsonl').open('w') for v in VARIANTS for part in ('train', 'dev')}
    counts = dict(train=0, dev=0, ineligible=0, truncated_completions=0)
    total = db.execute('SELECT COUNT(*) FROM posts WHERE audience=?', (audience,)).fetchone()[0]
    try:
        topics = [r[0] for r in db.execute('SELECT DISTINCT topic FROM posts WHERE audience=? ORDER BY topic', (audience,))]
        for topic in topics:
            sources = [dict(r) for r in db.execute("SELECT * FROM posts WHERE audience=? AND topic=? AND partition='train' AND aspects IS NOT NULL ORDER BY post_id", (audience, topic))]
            by_platform = {p: [r for r in sources if r['platform'] == p] for p in PLATFORMS}
            cursor = db.execute('SELECT * FROM posts WHERE audience=? AND topic=? ORDER BY post_id', (audience, topic))
            while targets := cursor.fetchmany(128):
                for target in targets:
                    paired = sample_source(target, by_platform)
                    if paired is None:
                        counts['ineligible'] += 1
                        continue
                    sp = paired['platform']
                    if len(tokenizer(target['text'], add_special_tokens=False)['input_ids']) + 1 > 256:
                        counts['truncated_completions'] += 1
                    for variant in VARIANTS:
                        prompt = render_budgeted_prompt(tokenizer, PROMPT_BUDGET, room=target['room'], topic=topic, domain=target['domain'], target_platform=target['platform'], source_platform=sp, source_text=paired['text'] if variant != 'target_lm' else None, aspects=json.loads(paired['aspects']) if variant == 'target_lm_aspect' else None, traits=profiles[f"{target['room']}::{sp}"] if variant == 'target_lm_trait' else None, attribute_origin='source')
                        record = dict(post_id=target['post_id'], cell_id=cell_id(target['room'], topic), room=target['room'], topic=topic, domain=target['domain'], platform=target['platform'], split='train', prompt=prompt, completion=target['text'], source_post_id=paired['post_id'] if variant != 'target_lm' else None, source_platform=sp if variant != 'target_lm' else None, conditioning_origin='source_post')
                        files[(variant, target['partition'])].write(json.dumps(record, sort_keys=True, ensure_ascii=False) + '\n')
                    counts[target['partition']] += 1
                report('preparing random-paired audience', sum(counts[k] for k in ('train', 'dev', 'ineligible')), total, 'candidate posts', audience=audience)
    finally:
        for f in files.values():
            f.close()
    write(marker, dict(identity=identity, counts=counts,
                       files={f.name: sha(f) for f in sorted(base.glob('*.jsonl'))}))
    return base, counts


_WORKER = None


def init_preparation_worker(out, identity, events):
    import os

    from transformers import AutoTokenizer

    from transfer_eval.data.token_cache import CachedTokenizer
    global _WORKER
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    tokenizer = CachedTokenizer(AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', local_files_only=True))
    profiles = json.loads((out / 'source_traits.json').read_text())['profiles']
    db = sqlite3.connect(f"{(out / 'corpus.sqlite3').resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    _WORKER = out, identity, events, tokenizer, profiles, db


def prepare_audience_worker(audience):
    out, identity, events, tokenizer, profiles, db = _WORKER
    def report(phase, completed, total, unit, **details):
        events.put(dict(audience=audience, completed=completed))
    return prepare_audience(out, audience, identity, tokenizer, profiles, db, report)


def prepare_parallel(out, audiences, identity, workers, totals):
    import multiprocessing
    import queue
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    from transfer_eval.progress import emit_progress
    context = multiprocessing.get_context('spawn')
    cached, done_posts = {}, {a: 0 for a in audiences}
    total = sum(totals.values())
    def report():
        emit_progress('preparing audiences in parallel', sum(done_posts.values()), total, 'candidate posts',
                      completed_audiences=len(cached), total_audiences=len(audiences), workers=workers)
    # The queue keeps child progress serialized by the parent, with one global ETA.
    events = context.Queue()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                initializer=init_preparation_worker, initargs=(out, identity, events)) as executor:
            pending = {executor.submit(prepare_audience_worker, a): a
                       for a in sorted(audiences, key=lambda a: (not (out / 'audience-cache' / slug(a) / 'manifest.json').exists(), -totals[a], a))}
            report()
            while pending:
                finished, _ = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
                while True:
                    try:
                        event = events.get_nowait()
                    except queue.Empty:
                        break
                    a = event['audience']
                    done_posts[a] = max(done_posts[a], event['completed'])
                for future in finished:
                    audience = pending.pop(future)
                    cached[audience] = future.result()
                    done_posts[audience] = totals[audience]
                report()
    finally:
        events.close()
        events.join_thread()
    return cached


def materialize(out, workers=1):
    """Only one coordinator may write preparation files in a dataset directory."""
    import fcntl
    with (out / '.preparation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another preparation process is using this dataset') from exc
        return _materialize(out, workers)


def _materialize(out, workers):
    """CPU preparation: random pairing cached once per audience, then fold assembly."""
    import shutil

    from transformers import AutoTokenizer

    from transfer_eval.data.build_training import TARGET_LM_PROMPT
    from transfer_eval.data.token_cache import CachedTokenizer
    from transfer_eval.progress import emit_progress
    manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['training_materialized']:
        raise RuntimeError('Training files are already frozen')
    for file, expected in manifest['files'].items():
        if sha(out / file) != expected:
            raise RuntimeError(f'Frozen input changed: {file}')
    tokenizer = CachedTokenizer(AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', local_files_only=True))
    profiles = json.loads((out / 'source_traits.json').read_text())['profiles']
    identity = dict(pairing=PAIRING, seed=SEED, corpus_sha256=manifest['files']['corpus.sqlite3'],
                    traits_sha256=sha(out / 'source_traits.json'), prompt_template=TARGET_LM_PROMPT,
                    prompt_budget=PROMPT_BUDGET, completion_budget=256,
                    renderer_sha256=sha(ROOT / 'src/transfer_eval/data/build_training.py'))
    training_counts = []
    with sqlite3.connect(f"{(out / 'corpus.sqlite3').resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        audiences = sorted({a for split in manifest['folds'] for a in split['train']})
        if workers < 1:
            raise ValueError('Preparation workers must be positive')
        totals = {a: db.execute('SELECT COUNT(*) FROM posts WHERE audience=?', (a,)).fetchone()[0] for a in audiences}
        cached = {}
        if workers > 1:
            cached = prepare_parallel(out, audiences, identity, min(workers, len(audiences)), totals)
        else:
            for index, audience in enumerate(audiences):
                emit_progress('preparing audiences', index, len(audiences), 'audiences', audience=audience)
                cached[audience] = prepare_audience(out, audience, identity, tokenizer, profiles, db)
        for fold, split in enumerate(manifest['folds']):
            base = out / f'fold-{fold}/training'
            marker = base / 'manifest.json'
            fold_identity = dict(identity, train_audiences=split['train'])
            if marker.exists():
                saved = json.loads(marker.read_text())
                if saved.get('identity') != fold_identity:
                    raise RuntimeError(f'Fold identity changed: {base}')
                for name, digest in saved['files'].items():
                    if sha(base / name) != digest:
                        raise RuntimeError(f'Fold file changed: {base / name}')
                training_counts.append(saved['counts'])
                continue
            if base.exists():
                raise RuntimeError(f'Unfinished preparation at {base}; preserve it before retrying')
            base.mkdir(parents=True)
            counts = dict(train=0, dev=0, ineligible=0, truncated_completions=0)
            for audience in split['train']:
                for key, value in cached[audience][1].items():
                    counts[key] += value
            if not counts['train'] or not counts['dev']:
                raise ValueError('Empty optimization or development pool')
            emit_progress(f'assembling fold-{fold}', 0, 8, 'files')
            for index, (variant, part) in enumerate((v, p) for v in VARIANTS for p in ('train', 'dev')):
                name = f'{variant}.{part}.jsonl'
                with (base / name).open('wb') as dest:
                    for audience in split['train']:
                        with (cached[audience][0] / name).open('rb') as source:
                            shutil.copyfileobj(source, dest, length=1024 * 1024)
                emit_progress(f'assembling fold-{fold}', index + 1, 8, 'files')
            write(marker, dict(identity=fold_identity, pairing=PAIRING, prompt_template=TARGET_LM_PROMPT,
                  selection={'source': 'train'}, conditioning_origin='source_post', platforms=list(PLATFORMS),
                  counts=counts, tokenizer='meta-llama/Llama-3.1-8B-Instruct', prompt_budget=PROMPT_BUDGET,
                  completion_budget=256, files={f.name: sha(f) for f in sorted(base.glob('*.jsonl'))}))
            training_counts.append(counts)
    manifest.update(training_materialized=True, training_counts=training_counts, pairing=PAIRING)
    manifest['files'].update({str(f.relative_to(out)): sha(f) for f in sorted(out.glob('fold-*/training/*')) if f.is_file()})
    write(out / 'manifest.json', manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT / 'data_v4')
    p.add_argument('--out', type=Path, default=DATA)
    p.add_argument('--post-limit', type=int, default=POST_LIMIT)
    p.add_argument('--materialize', action='store_true')
    p.add_argument('--workers', type=int, default=4, help='Parallel CPU audience workers (default: 4)')
    args = p.parse_args()
    if args.materialize:
        materialize(args.out, workers=args.workers)
    else:
        index(args.data_root, args.out, args.post_limit)


if __name__ == '__main__':
    main()
