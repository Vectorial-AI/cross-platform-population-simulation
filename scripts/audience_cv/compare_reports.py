"""Compare two audience-CV score reports cell by cell, for every shared system."""
import json
import sys

import numpy as np


def main(a_path, b_path):
    a, b = (json.load(open(p)) for p in (a_path, b_path))
    worst = 0.0
    for name in sorted(set(a['per_cell']) & set(b['per_cell'])):
        ca, cb = a['per_cell'][name], b['per_cell'][name]
        if set(ca) != set(cb):
            print(f'{name}: cell sets differ ({len(ca)} vs {len(cb)})')
            worst = np.inf
            continue
        for metric in ('source_cosine', 'target_trm', 'n_references', 'n_nonempty'):
            x = np.array([ca[c][metric] for c in sorted(ca)], float)
            y = np.array([cb[c][metric] for c in sorted(ca)], float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                print(f'{name}.{metric}: finite cells differ')
                worst = np.inf
                continue
            diff = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
            worst = max(worst, diff)
            print(f'{name:42s} {metric:14s} max |diff| {diff:.2e}')
    print(f'WORST {worst:.2e}')
    return worst


if __name__ == '__main__':
    sys.exit(0 if main(*sys.argv[1:3]) < 1e-6 else 1)
