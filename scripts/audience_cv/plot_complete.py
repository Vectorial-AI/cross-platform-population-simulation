"""Plot the complete fold report using its recorded common-cell estimates."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def main():
    root=Path(__file__).resolve().parents[2]
    report_path=root/'runs/audience-cv-75k/results/fold-0/scores-all-variants/report.test.embeddinggemma-300m-d512.json'
    report=json.loads(report_path.read_text())
    table=report['table']
    common=report['common_cells']
    names=[f'loreft_{v}_{c}' for v in ('target_lm','target_lm_paired','target_lm_aspect','target_lm_trait')
           for c in ('without_source','with_source')]
    assert all(n in table for n in names)
    assert all(table[n][m]['n_cells']==len(common) for n in names for m in ('source_cosine','target_trm'))
    stem=report_path.parent/'fold-0-all-variants-source-cosine-vs-target-trm'
    fig,ax=plt.subplots(figsize=(10,7))
    colors={'target_lm':'#2563eb','target_lm_paired':'#ea580c','target_lm_aspect':'#15803d','target_lm_trait':'#9333ea'}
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
            color={'identity':'#64748b','shuffle_control':'#a16207','target_sample':'#111827'}[name]
            marker={'identity':'s','shuffle_control':'X','target_sample':'*'}[name]
            label={'identity':'Identity: copy source','shuffle_control':'Shuffle: wrong cell','target_sample':'Target sample: authentic target'}[name]
        if y['n_cells']!=len(common):
            label+=f" ({y['n_cells']} TRM cells)"
        ax.errorbar(x['mean'],y['mean'],xerr=[[x['mean']-x['ci_low']],[x['ci_high']-x['mean']]],
                    yerr=[[y['mean']-y['ci_low']],[y['ci_high']-y['mean']]],
                    fmt=marker,color=color,markersize=8,capsize=3,label=label)
    ax.set(xlabel='Source cosine similarity (higher is better)',ylabel='Target TRM (lower is better)',
           title=f'Fold 0 · complete results: all 12 directions\nEmbeddingGemma-300m, 512d · {len(common)} common cells · 95% cell-bootstrap intervals')
    zoom=ax.inset_axes([.43,.44,.53,.48])
    for name in names:
        with_source=name.endswith('_with_source')
        variant=name.removeprefix('loreft_').removesuffix('_with_source' if with_source else '_without_source')
        x,y=table[name]['source_cosine'],table[name]['target_trm']
        zoom.errorbar(x['mean'],y['mean'],xerr=[[x['mean']-x['ci_low']],[x['ci_high']-x['mean']]],
                      yerr=[[y['mean']-y['ci_low']],[y['ci_high']-y['mean']]],
                      fmt='o' if with_source else '^',color=colors[variant],capsize=3)
    zoom.set_title('Detail: eight trained conditions',fontsize=9)
    zoom.tick_params(labelsize=8)
    zoom.grid(alpha=.2)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=180)
    plt.close(fig)
    print(stem.with_suffix('.png'))


if __name__=='__main__':
    main()
