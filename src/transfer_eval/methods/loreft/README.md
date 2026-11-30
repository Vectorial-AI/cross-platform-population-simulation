# LoReFT training

This directory implements Low-rank Linear Subspace ReFT from Wu et al.,
*[ReFT: Representation Finetuning for Language Models](https://arxiv.org/abs/2404.03592)*.
At each configured transformer layer it learns the paper's orthogonal low-rank
affine intervention on selected residual-stream positions. The base model stays
frozen.

The default follows the paper's starting recommendations: rank 4, tied weights
for the first and last prompt positions, and interventions on all layers. The
harness constraints remain fixed: Llama 3.1 8B Instruct, 4-bit NF4, batch size
1, maximum length 768, gradient accumulation 8, completion-only loss, and model
selection on dev loss. The adapter records its training variant and the exact
input hashes. It never reads test or heldout data.

Run every required variant separately:

```bash
for variant in target_lm target_lm_paired target_lm_aspect; do
  scripts/cluster/launch.sh -j "loreft-$variant" -- \
    src/transfer_eval/methods/loreft/train.py --variant "$variant"
done
```

`--layers`, `--rank`, `--first-n`, and `--last-n` expose the method-specific
axes. Use `--limit` only for a smoke test; it is recorded in the run metadata.
Checkpoints contain only intervention weights, optimiser state, and metadata.
The implementation does not depend on PEFT; PyTorch supplies the intervention
modules, Transformers loads the frozen model, and BitsAndBytes provides NF4.
