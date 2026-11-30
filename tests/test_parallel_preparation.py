"""Parallel preparation produces identical records and reuses completed inputs."""
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

from transfer_eval.data.build_training import render_budgeted_prompt
from transfer_eval.data.token_cache import CachedTokenizer

ROOT = Path(__file__).resolve().parents[1]


class CountingTokenizer:
    def __init__(self):
        self.calls = dict(ids=0, chat=0, decode=0)

    def __call__(self, text, **kwargs):
        self.calls['ids'] += 1
        return {'input_ids': list(text.encode())}

    def apply_chat_template(self, messages, **kwargs):
        self.calls['chat'] += 1
        return [0] * (len(messages[0]['content']) + 8)

    def decode(self, ids, **kwargs):
        self.calls['decode'] += 1
        return bytes(ids).decode()


def test_token_cache_preserves_prompts_and_reuses_work():
    raw = CountingTokenizer()
    cached = CachedTokenizer(raw, maxsize=8)
    kwargs = dict(room='room', topic='topic', domain='domain', source_text='source ' * 1000)
    expected = render_budgeted_prompt(CountingTokenizer(), **kwargs)
    assert render_budgeted_prompt(cached, **kwargs) == expected
    first = dict(raw.calls)
    assert render_budgeted_prompt(cached, **kwargs) == expected
    assert raw.calls == first
    # A different conditioning block still shares the source encoding.
    render_budgeted_prompt(cached, **kwargs, aspects=[{'name': 'aspect', 'score': 1}])
    assert raw.calls['ids'] == first['ids']
    ids = cached('mutable', add_special_tokens=False)['input_ids']
    ids.clear()
    assert cached('mutable', add_special_tokens=False)['input_ids']
    for i in range(30):
        cached(str(i), add_special_tokens=False)
    assert cached.ids.cache_info().currsize == 8


def test_spawn_parallel_matches_serial_and_resumes(tmp_path):
    # Supply a tiny offline tokenizer module to real spawned subprocess workers.
    (tmp_path / 'transformers.py').write_text('''import os
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs): return cls()
    def __call__(self, text, **kwargs):
        if os.environ.get('FAIL_TOKENIZATION'): raise RuntimeError('unexpected retokenization')
        return {'input_ids': list(text.encode())}
    def apply_chat_template(self, messages, **kwargs):
        if os.environ.get('FAIL_TOKENIZATION'): raise RuntimeError('unexpected retokenization')
        return [0] * (len(messages[0]['content']) + 8)
    def decode(self, ids, **kwargs): return bytes(ids).decode()
''')
    serial, parallel = tmp_path / 'serial', tmp_path / 'parallel'
    serial.mkdir()
    with sqlite3.connect(serial / 'corpus.sqlite3') as db:
        db.execute('CREATE TABLE posts(post_id TEXT PRIMARY KEY, audience TEXT, room TEXT, topic TEXT, domain TEXT, platform TEXT, text TEXT, partition TEXT, aspects TEXT)')
        for audience in ('A', 'B'):
            for platform in ('linkedin', 'reddit'):
                for part in ('train', 'dev'):
                    for i in range(3):
                        db.execute('INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?)',
                            (f'{audience}-{platform}-{part}-{i}', audience, audience.lower(), 'topic', 'domain', platform,
                             f'{platform} text {i}', part, '[{"name":"aspect","score":1}]'))
    profiles = {f'{a}::{p}': [{'title': 'trait', 'keywords': ['keyword']}]
                for a in ('a', 'b') for p in ('linkedin', 'reddit')}
    (serial / 'source_traits.json').write_text(json.dumps({'profiles': profiles}))
    import hashlib
    digest = hashlib.sha256((serial / 'corpus.sqlite3').read_bytes()).hexdigest()
    manifest = {'training_materialized': False, 'files': {'corpus.sqlite3': digest},
                'folds': [{'train': ['A', 'B'], 'test': []}, {'train': ['B'], 'test': ['A']}]}
    (serial / 'manifest.json').write_text(json.dumps(manifest))
    shutil.copytree(serial, parallel)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), TOKENIZERS_PARALLELISM='false')
    env.pop('HARNESS_PROGRESS', None)
    def prepare(path, workers, extra=None):
        subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/audience_cv/build.py'),
                        '--out', str(path), '--materialize', '--workers', str(workers)],
                       env={**env, **(extra or {})}, capture_output=True, text=True, check=True, timeout=60)
    # Interrupted files must be preserved, not used as complete inputs.
    partial = parallel / 'audience-cache/a'
    partial.mkdir(parents=True)
    (partial / 'partial.txt').write_text('interrupted')
    prepare(serial, 1)
    prepare(parallel, 2)
    assert list((parallel / 'abandoned-preparation').glob('*/a/partial.txt'))
    for f in serial.glob('fold-*/training/*'):
        assert f.read_bytes() == (parallel / f.relative_to(serial)).read_bytes()
    assert (serial / 'manifest.json').read_bytes() == (parallel / 'manifest.json').read_bytes()
    # Reassembling from complete audience caches must not tokenize anything.
    for fold in parallel.glob('fold-*'):
        shutil.rmtree(fold)
    (parallel / 'manifest.json').write_text(json.dumps(manifest))
    prepare(parallel, 2, {'FAIL_TOKENIZATION': '1'})
    for f in serial.glob('fold-*/training/*'):
        assert f.read_bytes() == (parallel / f.relative_to(serial)).read_bytes()


def test_mapping_chat_tokens_and_recorded_prompt_repair():
    from transfer_eval.data.build_training import (
        budget_recorded_prompt,
        chat_prompt_ids,
        render_prompt,
    )

    class MappingTokenizer(CountingTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return {'input_ids': super().apply_chat_template(messages, **kwargs), 'attention_mask': []}

    raw = MappingTokenizer()
    cached = CachedTokenizer(raw)
    kwargs = dict(room='room', topic='topic', domain='domain', source_platform='linkedin',
                  source_text='source ' * 1000, traits=[{'title': 'trait', 'keywords': ['keyword']}],
                  attribute_origin='source')
    recorded = render_prompt(**kwargs)
    assert len(chat_prompt_ids(raw, recorded)) > 512
    repaired = budget_recorded_prompt(cached, recorded)
    assert len(chat_prompt_ids(raw, repaired)) <= 512
    assert repaired == render_budgeted_prompt(raw, **kwargs)
    assert 'source audience behavioral profile' in repaired
    assert 'trait:\n- keyword' in repaired
    assert repaired.endswith('Write a Reddit post from this audience about this topic.\n')
    assert repaired == budget_recorded_prompt(raw, recorded)
