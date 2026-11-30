"""Measured CUDA batch selection without changing model weights."""
import gc
import time

import torch


def tune_batches(probe, candidates, device, memory_fraction=.85):
    """Choose the fastest measured batch that leaves CUDA memory headroom."""
    if device.type != 'cuda':
        raise RuntimeError('Automatic batch calibration requires a CUDA device')
    records = []
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    try:
        for size in candidates:
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            try:
                probe(size)  # Warm up kernels; include this pass in peak memory.
                torch.cuda.synchronize(device)
                started = time.monotonic()
                probe(size)
                torch.cuda.synchronize(device)
                seconds = time.monotonic() - started
                peak = torch.cuda.max_memory_allocated(device)
                safe = peak - baseline <= free * memory_fraction
                records.append(dict(batch_size=size, seconds=seconds, examples_per_second=size / seconds,
                                    peak_bytes=peak, baseline_bytes=baseline, total_bytes=total, safe=safe))
                if not safe:
                    break
            except torch.cuda.OutOfMemoryError:
                records.append(dict(batch_size=size, safe=False, oom=True))
                gc.collect()
                torch.cuda.empty_cache()
                break
    finally:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
    viable = [r for r in records if r['safe']]
    if not viable:
        raise RuntimeError(f'No batch fits with memory headroom: {records}')
    return max(viable, key=lambda r: r['examples_per_second'])['batch_size'], records
