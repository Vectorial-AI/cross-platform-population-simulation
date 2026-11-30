"""Scoring preserves failures, source matching, and minimum reference pools."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from transfer_eval.data.schema import TransferOutput


def test_source_pairing_and_minimum_pool():
    scripts = Path(__file__).resolve().parents[1] / 'scripts/audience_cv'
    sys.path.insert(0, str(scripts))
    # score.py imports its sibling as `build`; restore the module cache afterwards so
    # other tests that load a different `build` module are unaffected.
    previous = sys.modules.get('build')
    try:
        spec = importlib.util.spec_from_file_location('audience_score', scripts / 'score.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        if previous is None:
            sys.modules.pop('build', None)
        else:
            sys.modules['build'] = previous
    class Space:
        def encode(self, texts):
            return np.array([[1.,0.] if t=='same' else [0.,1.] for t in texts])
    outputs = [TransferOutput(task_id=str(i), cell_id='cell', transfer_fn='x', output_text='same') for i in range(4)]
    outputs.append(TransferOutput(task_id='failed',cell_id='cell',transfer_fn='x',output_text='',meta={'ok':False}))
    def trm(g,r,**kwargs):
        assert len(g)==4 and len(r)==4
        assert kwargs['n_permutations']==0
        return .125, None, None
    cells = {'cell': {'reddit':['r1','r2','r3','r4']}}
    result = module.score(outputs,{str(i):'same' for i in range(4)},cells,
                          {p:'other' for p in cells['cell']['reddit']},'reddit',Space(),4,trm)['cell']
    assert result['source_cosine']==1. and result['target_trm']==.125
    assert result['failure_rate']==.2 and result['n_rows']==5
    cells['cell']['reddit']=['r1']
    result=module.score(outputs,{str(i):'same' for i in range(4)},cells,{'r1':'other'},'reddit',Space(),4,trm)['cell']
    assert np.isnan(result['target_trm'])
