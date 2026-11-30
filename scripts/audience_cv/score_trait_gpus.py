"""Score fold 0 traits on four GPUs, then combine all eight conditions."""
import concurrent.futures
import json
import os
import subprocess
from collections import defaultdict

import numpy as np
from build import ROOT, write
from score import plot

from transfer_eval.metrics.base import bootstrap_ci


def main():
    base=ROOT/'runs/audience-cv-75k/results/fold-0'
    dest=base/'scores-all-variants'
    dest.mkdir(exist_ok=True)
    def worker(index):
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(index), HF_HUB_CACHE=str(ROOT/'runs/embedding-model-cache'),
                   HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
        with (dest/f'gpu-{index}.log').open('a') as log:
            subprocess.run([str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/audience_cv/score.py'),
                '--fold','0','--variants','target_lm_trait','--threads','4','--require-cuda',
                '--worker-index',str(index),'--worker-count','4','--output-dir',str(dest/f'gpu-{index}')],
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker,range(4)))
    old=json.loads((base/'scores/report.test.embeddinggemma-300m-d512.json').read_text())
    all_cells=defaultdict(dict,old['per_cell'])
    hashes=dict(old['input_sha256'])
    for index in range(4):
        report=json.loads((dest/f'gpu-{index}/report.test.embeddinggemma-300m-d512.json').read_text())
        assert report['embedding_space']==old['embedding_space']
        for name,cells in report['per_cell'].items():
            if name.startswith('loreft_target_lm_trait_'):
                all_cells[name].update(cells)
        hashes.update(report['input_sha256'])
    names=[n for n in all_cells if n.startswith('loreft_')]
    assert len(names)==8
    common=set.intersection(*[{c for c,v in all_cells[n].items() if np.isfinite(v['source_cosine']) and np.isfinite(v['target_trm'])} for n in names])
    table={}
    for name,cells in all_cells.items():
        table[name]={}
        for metric in ('source_cosine','target_trm'):
            values=[cells[c][metric] for c in sorted(common) if c in cells and np.isfinite(cells[c][metric])]
            mean,lo,hi=bootstrap_ci(values,n_boot=500,seed=20260722)
            table[name][metric]=dict(mean=mean,ci_low=lo,ci_high=hi,n_cells=len(values))
    old.update(table=table,per_cell=all_cells,common_cells=sorted(common),input_sha256=hashes)
    old['notes']['aggregation']='Unweighted mean over the same finite cells for all eight system columns'
    write(dest/'report.test.embeddinggemma-300m-d512.json',old)
    plot(old,dest)
    print('COMPLETE',dest,flush=True)


if __name__=='__main__':
    main()
