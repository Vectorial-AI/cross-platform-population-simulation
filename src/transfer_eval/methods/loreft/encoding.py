"""Bounded parallel tokenization and reusable, memory-mapped encoded examples."""
import hashlib
import json
import multiprocessing
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from transfer_eval.progress import emit_progress


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

_TOKENIZER = None
_OPTIONS = None


def init_encoder(base_model, options):
    from transformers import AutoTokenizer

    from transfer_eval.data.token_cache import CachedTokenizer
    global _TOKENIZER, _OPTIONS
    _TOKENIZER = CachedTokenizer(AutoTokenizer.from_pretrained(base_model, local_files_only=True))
    _OPTIONS = options


def encode_chunk(records):
    from .train import encode
    return [encode(_TOKENIZER, r, **_OPTIONS) for r in records]


class EncodedDataset:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.index = np.load(self.directory / 'index.npy', mmap_mode='r')
        self.tokens = np.memmap(self.directory / 'tokens.bin', dtype=np.int32, mode='r')
        self.completion_logits_only = False

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        offset, prompt, completion, truncated = (int(v) for v in self.index[i])
        ids = self.tokens[offset:offset + prompt + completion].tolist()
        return dict(input_ids=ids, labels=[-100] * prompt + ids[prompt:], n_prompt=prompt,
                    n_completion=completion, truncated=bool(truncated),
                    completion_logits_only=self.completion_logits_only)


def encode_records(records, tokenizer, options, workers, directory, identity, phase, chunk_size=512):
    from .train import encode
    directory = Path(directory)
    # Scheduling options do not change cache identity or encoded examples.
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = directory / fingerprint
    marker = directory / 'ready.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['identity'] != identity or saved['rows'] != len(records):
            raise RuntimeError('Encoded cache identity mismatch')
        for name, size in saved['sizes'].items():
            if (directory / name).stat().st_size != size:
                raise RuntimeError('Encoded cache file size changed')
        for name, expected in saved['hashes'].items():
            if file_sha(directory / name) != expected:
                raise RuntimeError('Encoded cache contents changed')
        emit_progress(phase, len(records), len(records), 'posts', encoded_cache_reused=True)
        return EncodedDataset(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Only incomplete encoded cache files are rebuilt; prepared examples are untouched.
    index = np.lib.format.open_memmap(directory / 'index.npy', mode='w+', dtype=np.uint64,
                                    shape=(len(records), 4))
    offset, completed = 0, 0
    emit_progress(phase, 0, len(records), 'posts', workers=workers)
    with (directory / 'tokens.bin').open('wb') as stream:
        def consume(examples):
            nonlocal offset, completed
            for e in examples:
                ids = np.asarray(e['input_ids'], dtype=np.int32)
                stream.write(ids.tobytes())
                index[completed] = offset, e['n_prompt'], e['n_completion'], int(e['truncated'])
                offset += len(ids)
                completed += 1
            emit_progress(phase, completed, len(records), 'posts', workers=workers)
        if workers == 1:
            for start in range(0, len(records), chunk_size):
                consume([encode(tokenizer, r, **options) for r in records[start:start + chunk_size]])
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                    initializer=init_encoder, initargs=(tokenizer.name_or_path, options)) as executor:
                pending, buffered = {}, {}
                submitted, next_chunk = 0, 0
                while next_chunk * chunk_size < len(records):
                    # Bound in-flight records and results; preserve original sorted order.
                    while submitted * chunk_size < len(records) and len(pending) + len(buffered) < workers * 2:
                        start = submitted * chunk_size
                        pending[executor.submit(encode_chunk, records[start:start + chunk_size])] = submitted
                        submitted += 1
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        buffered[pending.pop(future)] = future.result()
                    while next_chunk in buffered:
                        consume(buffered.pop(next_chunk))
                        next_chunk += 1
    index.flush()
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(identity=identity, rows=completed,
        sizes={name: (directory / name).stat().st_size for name in ('index.npy', 'tokens.bin')},
        hashes={name: file_sha(directory / name) for name in ('index.npy', 'tokens.bin')}), sort_keys=True))
    temporary.replace(marker)
    return EncodedDataset(directory)
