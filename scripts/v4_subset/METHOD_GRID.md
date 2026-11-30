# One-direction audience-holdout method grid

Launch: `.venv/bin/python scripts/v4_subset/method_grid.py --execute`

Status: `.venv/bin/python scripts/v4_subset/method_grid.py --status`

The default run directory is `runs/method-grid-source-only-20261010`.
The launcher refuses an existing directory and verifies the frozen inputs before
GPU work. It uses GPUs 0–7, one process per GPU, with a dynamic work queue.
No inference benchmark is performed. The launch requested by the user is detached;
its driver log is `runs/method-grid-source-only-launch-20261010.log`.

## Design

The existing 960-post selection is reused without changing membership:
four optimization/development subpopulations and two unseen test subpopulations.
There are 336 Reddit training completions, 48 Reddit development completions,
and 96 LinkedIn test inputs across four test cells. Each system emits four
candidates per test input, including rows for persistent failures. All scoring
uses test only. Development never enters the scoring pool.

Twelve adapters are trained from scratch: soft prompt, LoRA, and LoReFT for each
of base, paired, aspect, and trait training context. Each adapter generates both
with-source and without-source outputs. Additive steering fits four train-only
global vectors under the corresponding contextualized post representations.
Its source-platform examples mirror the target-platform training template;
all retrieval is confined to optimization training. Hidden activations are
mean-pooled over post-body tokens, excluding prompt tokens.

Steering chooses its layer and magnitude using the minimum completion-token
development NLL over the unsteered baseline and layers 8/16/24 with magnitudes
0.02/0.05/0.1 of mean activation norm. This explicitly uses a likelihood criterion,
not the historical generation-based sweep; zero steering may be selected. One
selected intervention is reused across the two inference styles. No test text or
test scores are used for selection.

Direct prompting has no training stage. Base and paired render identical prompts
in this protocol, so paired is an explicitly recorded alias of base. Aspect and
trait have distinct prompts. The three deterministic/reference strategies do not
depend on context or source-availability flags and are computed once. Their
outputs are reusable across those labels; they are not 24 independent experiments.
Identity always returns the task's designated source text. Target sampling uses
the scored target pool and is overlapping calibration, not independent generation.

## Fixed settings and efficiency

- Llama 3.1 8B Instruct, 4-bit NF4 with double quantization, bf16 computation.
- Training microbatch one, gradient accumulation eight, maximum sequence 2,320 (2,048 prompt + 256 completion + 16 virtual tokens).
- LoRA: rank 16 across attention and MLP projections, learning rate 0.0001,
  up to 12 epochs, patience three.
- Soft prompt: 16 virtual tokens, sampled-vocabulary initialization, learning
  rate 0.003, up to 20 epochs, patience four. Sixteen virtual tokens are reserved separately from the 2,048-token textual prompt budget.
- LoReFT: rank four, all 32 layers, tied first/last prompt-token interventions,
  learning rate 0.004, up to 12 epochs, patience three; completion-only logits.
- All generation: four draws, temperature 1.0, top-p 0.95, maximum 255 new tokens.
  This retains the frozen pilot's length budget, not the historical 512-token cap.
- Batch size 32, length-sorted prompts to reduce padding, KV caching enabled.
  Failed batches are recursively split; persistent singleton errors produce
  explicit failed rows. Actual batch size and seed are recorded per output.
- Model stays loaded across both inference styles. Activation fitting bypasses
  the vocabulary head. CPU thread pools are bounded to avoid oversubscription.

Training and inference prompts are rebuilt by `source_only_protocol.py`. Pairing is
uniform seeded random selection from the exact opposite-platform/topic/audience
optimization-training cell. Paired and aspect training share the selected source.
Aspect prompts contain every source annotation and no target annotation. Trait
prompts contain only the source-platform audience profile. The full profile is used
when the complete chat-wrapped prompt fits 2,048 tokens. Otherwise every trait title,
every keyword, and the first two complete descriptions per trait are retained.
If that complete fallback does not fit, preparation fails rather than truncating.
The completed preflight found a maximum target-training/inference prompt of 1,164
tokens. All six LinkedIn profiles use the requested fallback. Frozen inputs and
per-prompt selection metadata are written under `prepared/`; the original corpus
and selection are unchanged. No target-test annotation or profile is rendered. The supplied annotations/profiles
still carry the upstream-construction limitation described in the pilot protocol.
Adding trait as an accepted variant in the existing LoRA and soft-prompt trainers
does not alter their other training paths.

## Outputs and metrics

`status.json` records each arm and GPU. `logs/` contains training and generation
logs. Output files are atomically written under `evaluation/`, after verification
of all task/sample IDs. The controller waits for all arms before computing controls
and evaluation. It reports failed arms rather than silently dropping their columns.

The automatic evaluation includes structural, classifier, distributional, semantic,
TRM, and degeneracy metrics in 512-dimensional EmbeddingGemma space. This includes
structural and topic JSD; topic JSD remains diagnostic with its documented caveat.
It does not invoke an external LLM judge or generate new aspect annotations.
The result is `evaluation/report.test.embeddinggemma-300m-d512.json`.

The full repository test suite has a pre-existing missing `build_dataset` import
during collection. This launcher uses the independent frozen-data audit instead
of that missing builder. Training selection that produces no saved adapter is an
explicit arm failure, never a silent substitution of the frozen base model.

## Superseded run

The earlier `runs/method-grid-audience-holdout-20261010` run was cancelled at the
user’s request because its conditioning did not match this protocol. Its process
group was terminated and its status marked cancelled. No checkpoints from that run
are reused. Do not combine the two sets of results. The current restart uses fresh
adapters, preserved post splits, and the corrected prompts.

### Live status page

Run `.venv/bin/python scripts/v4_subset/status_page.py` to serve a read-only
monitor on `http://127.0.0.1:8765`. It reads the run status and worker logs and
refreshes every ten seconds. Use `--run-dir PATH` or `--port PORT` for another run.
From a laptop, forward the port with
`ssh -N -L 8765:127.0.0.1:8765 <user>@<host>`.

Training estimates extrapolate observed steps to the maximum epoch budget.
Generation estimates require two observed progress updates. Full job estimates
use generation throughput or completed jobs of the same method; queued estimates
also account for the eight-GPU FIFO queue. Unknown timings remain explicitly
unknown, including the final metrics evaluation. The page does not modify or
restart the experiment.

### Recovering the current grid

`recover_grid.py` replaces the original controller while leaving its live GPU
workers running. It records their PIDs, preserves completed outputs, and queues
failed and unstarted arms on GPUs as they become free. Adopted workers are marked
complete only after they exit and both source-condition output inventories and
metadata files validate. The final controls and metric evaluation run after all
arms succeed. Earlier failure logs remain alongside each retry log.

The October 10 LoReFT retry repairs a missing `prompt_template` field in the
training manifest. The field records the existing `TARGET_LM_PROMPT`; no prepared
prompts, pairs, examples, splits, or hyperparameters were changed. The run manifest
records the repair and updated metadata checksum.
