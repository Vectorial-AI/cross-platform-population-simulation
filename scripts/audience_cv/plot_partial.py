"""Plot a frozen snapshot of completed direction reports without more scoring."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
from build import ROOT, sha, write

from transfer_eval.metrics.base import bootstrap_ci

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,default=ROOT/'runs/audience-cv-75k/results/fold-0/scores')
    args=parser.parse_args()
    paths=sorted(args.scores.glob('*_to_*.embeddinggemma-300m-d512.json'))
    names=[f'loreft_{v}_{c}' for v in ('target_lm','target_lm_paired','target_lm_aspect')
           for c in ('without_source','with_source')]
    cells=defaultdict(dict)
    space=None
    for path in paths:
        report=json.loads(path.read_text())
        current=report['identity']['embedding_space']
        if space is not None and current!=space:
            raise RuntimeError('Direction reports use different embedding spaces')
        space=current
        for name,values in report['per_cell'].items():
            cells[name].update({f'{path.name.split(".")[0]}::{cid}':v for cid,v in values.items()})
    common=set.intersection(*[{cid for cid,v in cells[n].items()
                              if np.isfinite(v['target_trm']) and np.isfinite(v['source_cosine'])} for n in names])
    if not common:
        raise RuntimeError('No common finite cells in completed reports')
    table={}
    for name,values in sorted(cells.items()):
        table[name]={}
        for metric in ('source_cosine','target_trm'):
            scores=[values[cid][metric] for cid in sorted(common)
                    if cid in values and np.isfinite(values[cid][metric])]
            mean,lo,hi=bootstrap_ci(scores,n_boot=500,seed=20260722)
            table[name][metric]=dict(mean=mean,ci_low=lo,ci_high=hi,n_cells=len(scores))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stem=args.scores/f'partial-source-cosine-vs-target-trm-{stamp}'
    result=dict(status='partial',embedding_space=space,common_cells=sorted(common),table=table,
                completed_directions=[p.name.split('.')[0] for p in paths],
                input_sha256={p.name:sha(p) for p in paths},
                bootstrap=dict(unit='audience-topic-direction cell',n_resamples=500,seed=20260722))
    write(stem.with_suffix('.json'),result)
    fig,ax=plt.subplots(figsize=(10,7))
    colors={'target_lm':'#2563eb','target_lm_paired':'#ea580c','target_lm_aspect':'#15803d'}
    for name in names+['identity','shuffle_control','target_sample']:
        m=table[name]
        x,y=m['source_cosine'],m['target_trm']
        if name.startswith('loreft_'):
            with_source=name.endswith('_with_source')
            variant=name.removeprefix('loreft_').removesuffix('_with_source' if with_source else '_without_source')
            color=colors[variant]
            marker='o' if with_source else '^'
            label=variant.replace('_','-')+(' · source text' if with_source else ' · no source text')
        else:
            color={'identity':'#64748b','shuffle_control':'#9333ea','target_sample':'#111827'}[name]
            marker={'identity':'s','shuffle_control':'X','target_sample':'*'}[name]
            label={'identity':'Identity: copy source','shuffle_control':'Shuffle: wrong cell','target_sample':'Target sample: authentic target'}[name]
        if y['n_cells']!=len(common):
            label+=f" ({y['n_cells']} TRM cells)"
        ax.errorbar(x['mean'],y['mean'],xerr=[[x['mean']-x['ci_low']],[x['ci_high']-x['mean']]],
                    yerr=[[y['mean']-y['ci_low']],[y['ci_high']-y['mean']]],
                    fmt=marker,color=color,markersize=8,capsize=3,label=label)
    ax.set(xlabel='Source cosine similarity (higher is better)',ylabel='Target TRM (lower is better)',
           title=f'Fold 0 · partial results: {len(paths)} of 12 directions\nEmbeddingGemma-300m, 512d · {len(common)} common cells · 95% cell-bootstrap intervals')
    zoom=ax.inset_axes([.43,.44,.53,.48])
    for name in names:
        with_source=name.endswith('_with_source')
        variant=name.removeprefix('loreft_').removesuffix('_with_source' if with_source else '_without_source')
        x,y=table[name]['source_cosine'],table[name]['target_trm']
        zoom.errorbar(x['mean'],y['mean'],xerr=[[x['mean']-x['ci_low']],[x['ci_high']-x['mean']]],
                      yerr=[[y['mean']-y['ci_low']],[y['ci_high']-y['mean']]],
                      fmt='o' if with_source else '^',color=colors[variant],capsize=3)
    zoom.set_title('Detail: six trained conditions',fontsize=9)
    zoom.tick_params(labelsize=8)
    zoom.grid(alpha=.2)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=180)
    plt.close(fig)
    print(json.dumps(dict(plot=str(stem.with_suffix('.png')),report=str(stem.with_suffix('.json')),
                         directions=len(paths),common_cells=len(common),table=table),indent=2))


if __name__=='__main__':
    main()
