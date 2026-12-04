# CROPS: cross-platform population simulation

Code for **CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human
Populations Across Platforms**.

| | |
|---|---|
| Paper | [arXiv:2612.04410](https://arxiv.org/abs/2612.04410) |
| Dataset access | [runvectorial.com/research-data](https://www.runvectorial.com/research-data) |
| License | [MIT](LICENSE) (code only; the dataset has its own terms) |

This repository holds the evaluation harness for **cross-platform audience transfer
functions**: given the manner in which an occupational audience expresses itself on
LinkedIn, predict how the same audience expresses itself on Reddit. It also holds
the corpus-construction pipeline used to build CROPS.

The harness fixes the splits, the baselines, and the metric suite, so that every
transfer function, from prompted language-model rewriting to trained adapters and
activation steering, is scored identically and without per-experiment modification.

```
CSV ──► build ──► JSONL splits ──► transfer ──► outputs ──► evaluate ──► report
                  (bilateral cells)  (fn registry)          (metric registry)
```

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/) and installs into an
isolated virtual environment.

```bash
uv venv --python 3.12
uv pip install -e .

# Optional neural embedding backend (adds torch and sentence-transformers)
uv pip install -e ".[embeddings]"

# Optional remote steering on NDIF (adds nnsight)
uv pip install -e ".[ndif]"
```

Credentials for the LLM-backed components are read from `.env`:

```bash
echo "OPENROUTER_API_KEY=sk-or-..." >> .env
echo "NDIF_API_KEY=..." >> .env          # only for the steering_ndif arm
```

## Data

The dataset, run outputs, and trained checkpoints are **not included in this
repository and are not distributed through GitHub**. The commands below expect the
dataset under `data/` at the repository root and write their outputs under `runs/`;
both paths are excluded from version control. The scripts that constructed the
corpus are in [scripts/corpus/](scripts/corpus/README.md).

The derived artifacts, the topic and aspect vocabularies, trait profiles,
stylometric deltas and the behavioural codebook, are openly available and need no
request. The post corpus is released with personal data removed, under a Data Use
Agreement, and each request is reviewed individually. Both are at
[runvectorial.com/research-data](https://www.runvectorial.com/research-data).

## Usage

Dataset construction, the non-LLM baselines, and the full non-LLM metric suite
execute entirely offline:

```bash
.venv/bin/transfer-eval build
.venv/bin/transfer-eval transfer --fn identity target_sample shuffle_control
.venv/bin/transfer-eval evaluate --split test
```

The LLM-backed components require a key. Evaluate on the merged `heldout` split
and draw several candidates per source post; both widen coverage at no data cost
(see [docs/01-dataset.md](docs/01-dataset.md) and
[docs/02-transfer-functions.md](docs/02-transfer-functions.md)):

```bash
.venv/bin/transfer-eval --run-dir runs/scaled transfer \
    --fn llm_rewrite llm_fewshot --split heldout --n-samples 4 \
    --model claude-opus --tag claude
.venv/bin/transfer-eval --run-dir runs/scaled transfer \
    --fn llm_rewrite --split heldout --n-samples 4 --model gpt-5.6 --tag gpt
.venv/bin/transfer-eval --run-dir runs/scaled evaluate --split heldout --metrics \
    structural classifier distributional trm semantic degeneracy judge
```

The embedding space that the semantic, distributional and TRM metrics are
computed in is selected on `evaluate`, and reported results should be replicated
under a second one. Values from two spaces are not comparable, so the report is
filed under the space that produced it rather than replacing the previous one:

```bash
.venv/bin/transfer-eval --run-dir runs/scaled evaluate --split heldout \
    --embedding-model google/embeddinggemma-300m --embedding-dim 256
# -> runs/scaled/report.heldout.embeddinggemma-300m-d256.json
```

The trained methods (soft prompt, LoRA, LoReFT, activation steering and its
variants) live under `src/transfer_eval/methods/`, each with its own README.

## Tests

```bash
uv pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q
.venv/bin/ruff check src/
```

The suite covers the statistical core: that TRM recovers its theoretical null, that
it detects the under-dispersion signature for which it was adopted, and that the
shared numerical helpers behave correctly at their boundaries. Defects in these
would not raise an exception but would instead yield a plausible yet incorrect
result table.

## Report generation

`experimental-notes/build.py` (with `build_study2.py` and `build_study4.py` for the
later studies) generates a self-contained static report from the run JSON. It
writes raw HTML with inline SVG and one stylesheet into `experimental-notes/`:

```bash
.venv/bin/python experimental-notes/build.py
```

Figures and qualitative examples are both extracted from the report JSON and the run
outputs rather than transcribed, so the report cannot silently drift from the data it
describes. The build is deterministic: rebuilding without changing the reports produces
byte-identical pages.

## Documentation

| Document | Contents |
|---|---|
| [docs/00-experimentation-guide.md](docs/00-experimentation-guide.md) | **Start here.** The reasoning behind the harness and the rules it enforces |
| [docs/01-dataset.md](docs/01-dataset.md) | Bilateral cells, split design, JSONL schemas |
| [docs/02-transfer-functions.md](docs/02-transfer-functions.md) | The interface, the baselines, and how to add a new function |
| [docs/03-metrics.md](docs/03-metrics.md) | Each metric, its interpretation, and its failure modes |
| [docs/04-interpreting-results.md](docs/04-interpreting-results.md) | A worked reading of an observed result table |
| [docs/05-limitations.md](docs/05-limitations.md) | Questions this harness cannot currently answer |
| [docs/06-reporting.md](docs/06-reporting.md) | Figure conventions and the report generator |
| [docs/09-cluster-training-config.md](docs/09-cluster-training-config.md) | Measured memory ceiling, the required batch and sequence settings, and the three training variants |
| [docs/10-aspect-vocabulary-coverage.md](docs/10-aspect-vocabulary-coverage.md) | Which cells the aspect vocabulary covers and which are missing |
| [docs/11-ndif-steering.md](docs/11-ndif-steering.md) | The steering construction run remotely at 70B and 405B |

## Design commitments

**Evaluation is distributional rather than pairwise.**
No one-to-one correspondence exists between posts across platforms, so no generated
post has a gold reference. Every metric compares a *pool* of generated posts against
a *pool* of authentic target posts within a single bilateral cell. This excludes
BLEU- and ROUGE-style scoring and determines the remainder of the design.

**Baselines establish the attainable range before any system is evaluated.**
`identity` (reproducing the source) is the floor on transfer and simultaneously the
ceiling on semantic preservation. `target_sample` (an authentic target post) is the
practical ceiling. `shuffle_control` (an authentic target post drawn from a
different topic) is the negative control that detects style-only matching. A metric
that fails to separate these three is not measuring transfer and should not be
relied upon for substantive systems.

**Style and semantics are measured separately and against one another.**
The principal risk is that embeddings may organise posts by writing style rather
than by subject. Every embedding-based metric is therefore reported twice: once in
the raw space, and once with the platform-discriminating directions projected out.
A function that performs well in the raw space but no better than `shuffle_control`
after style removal has learned only the tone.

**Distribution matching is assessed with a small-sample-appropriate statistic.**
Bilateral cells contain tens of posts, not thousands. The harness therefore adopts
the Triangle-Rank Metric of Chan et al. (LREC-COLING 2024), which was designed for
precisely this regime and which penalises generation at the mode of the reference
distribution, the dominant failure mode of prompt-based rewriting. TRM is defined
over a pairwise distance (cosine in the harness embedding space); that base
distance is recorded in every report and values computed over different distances
are not comparable.

**A difference is a finding only when the intervals separate.** Cell-level scores
are bootstrapped over cells, and the report generates a resolution table by
running the overlap test over every stated comparison.

## Repository layout

```
src/transfer_eval/
  config.py              sweepable settings; model and embedding registries
  llm.py                 cached OpenRouter client (Claude, GPT, Gemini, Grok)
  evaluate.py            evaluation driver, aggregation, and reporting
  cli.py                 build / transfer / evaluate / report / models
  data/
    schema.py            PostRecord, CellRecord, TransferTask, TransferOutput
    build_dataset.py     CSV to bilateral cells to train/val/test JSONL
    build_training.py    prompt rendering shared by training and inference
  features/
    stylometry.py        21 interpretable writing-style features
    embeddings.py        embedding backends and style-residual projection
  transfer/
    base.py              TransferFunction interface and registry
    baselines.py         identity, target_sample, shuffle_control
    llm_rewrite.py       zero-shot and few-shot LLM rewriters
    ...                  one adapter per trained method (lora, loreft, steering, ...)
  methods/               training and fitting code for each trained method
  metrics/
    base.py              Metric interface, EvalContext, shared statistics
    classifier.py        platform-classifier confusion and calibration
    structural.py        per-feature distributional agreement
    distributional.py    MMD, centroid distance, topic JSD
    trm.py               Triangle-Rank Metrics and Frechet distance
    semantic.py          semantic preservation and degeneracy guards
    aspect.py            aspect-prevalence matching from a frozen rater
    judge.py             LLM-as-a-judge, framed as a discrimination task

scripts/
  corpus/                corpus construction: ingest, preprocess, topics, aspects, style
  cluster/               GPU job launch, checkpoint/resume, and study pipelines
  audience_cv/           audience-holdout training and inference on the full corpus
  v3_subset/             balanced-subset LoReFT study
  *.py                   Study 4 corpus builders and audits, analysis, and plotting

experimental-notes/      report generators (build*.py) and stylesheet
tests/                   statistical core, leakage guards, and pipeline contracts
```

## Dataset state

Constructed from `final_dataset_v1.csv` under default settings:

- **30 bilateral cells** (6 dense, 4 reserved for zero-shot generalisation)
- **939 posts** and **419 transfer tasks**
- Source platform LinkedIn; target platform Reddit
- Evaluation uses the merged `heldout` split: **126 source posts**, four candidates
  drawn per post, giving 504 generated posts per language-model configuration

Metric coverage on that run: 22 cells for the classifier and content metrics, 15
for the writing-habit and distribution metrics, 10 for the group-similarity
metric.

Coverage, rather than harness capability, is the binding constraint: only 30 of
1,525 `final_topic` clusters carry at least five posts on both platforms. See
[docs/05-limitations.md](docs/05-limitations.md).

## Reproducing the transfer-function experiments

The two transfer-function experiments in the paper use the V4 corpus under
`data_v4/`, which is not included here. Each step writes under `runs/`.

**Method comparison (LinkedIn to Reddit, all methods).**

```bash
.venv/bin/python scripts/v4_subset/build.py                     # 960-post subset
.venv/bin/python scripts/v4_subset/method_grid.py --execute \
    --source-in-annotation-training --run-dir runs/method-grid   # all methods and variants
```

Omitting `--source-in-annotation-training` trains the Aspect and Trait variants on
their annotations only, which is the ablation reported in the appendix. `--jobs`
and `--reuse-from` rerun a subset of jobs and reuse the rest, refusing any job
whose inputs changed. LoReFT uses the same trainer as the four-platform
experiment; no completion in this subset exceeds the token budget, so the two
encode every training example identically.

**Four-platform LoReFT (12 directions, held-out subpopulations).**

```bash
.venv/bin/python scripts/audience_cv/build.py                   # index, deduplicate, 75k sample
.venv/bin/python scripts/audience_cv/build.py --materialize     # training examples per fold
.venv/bin/python scripts/audience_cv/run.py --execute           # train and generate
.venv/bin/python scripts/audience_cv/rescore.py --pool full \
    --out runs/audience-cv-75k/results/fold-0/rescore-full-references
```

`score.py` scores against references from the 75,000-post sample. `rescore.py
--pool full` draws them from the full deduplicated corpus, as reported in the
paper, and `--pool subset` reproduces `score.py` for comparison with
`compare_reports.py`.

## Citation

```bibtex
@article{raj2026crops,
  title         = {{CROss Domain Platform Simulation (CROPS):
                    Holistic Simulation of Human Populations
                    Across Platforms}},
  author        = {Raj, Anaant and Raj, Ayush and
                   Wang, Lin-Chiun and Chan, David M. and
                   Chang, Serina and Singh, Taranveer},
  year          = {2026},
  journal       = {arXiv preprint arXiv:2612.04410},
  eprint        = {2612.04410},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SI},
  doi           = {10.48550/arXiv.2612.04410},
  url           = {https://arxiv.org/abs/2612.04410}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE).

The dataset is released separately and under its own terms. It contains material
originating from LinkedIn, Reddit, X and Quora, which remains subject to those
platforms' terms and to the rights of the content owners. The code license grants
no permission in respect of that material.

## References

Chan, D. M., Ni, Y., Ross, D. A., Vijayanarasimhan, S., Myers, A., and Canny, J. F.
*Distribution Aware Metrics for Conditional Natural Language Generation.*
LREC-COLING 2024, pp. 5064–5095.
