# Corpus construction

The scripts in this directory build the four-platform corpus that the harness consumes:
`final_dataset_v4.csv`, the aspect vocabularies under `aspects_v4/`, and the stylometric
profiles. `scripts/audience_cv/build.py` reads the first two directly.

These are the scripts as they were run, with credentials, endpoints and machine paths
removed. They are standalone programs, not part of the `transfer_eval` package, and are
not covered by the test suite or the `ruff` check.

No data is stored here. The raw export, the intermediate files and the final dataset are
distributed separately.

## Stages

Run the stages in this order. Each script documents its own inputs, outputs and options in
its module docstring.

| Stage | Script | Reads | Writes |
|---|---|---|---|
| 1. Ingest | `ingest/download_from_links.py` | `download-links.csv` | `downloads/*.csv.gz`, `raw_corpus/` |
| | `ingest/extract_signals.py` | `downloads/` | `final_corpus_raw.csv`, `raw_corpus/traits/*.json` |
| 2. Preprocess | `preprocess/preprocessing.py` | `final_corpus_raw.csv` | `final_corpus_preprocessed.csv`, `filter_report.json`, `filtered_samples.json` |
| 3. Topics | `topics/build_topic_clusters.py` | `final_corpus_preprocessed.csv` (rows with an empty `text` field are dropped) | `bertopic_v4/<domain>/` (embeddings, cluster labels, `cluster_posts_v4.csv`) |
| | `topics/name_topic_clusters.py` | `bertopic_v4/<domain>/` | `canonical_vocabulary_<domain>.json` |
| | `topics/prune_noise_clusters.py` | `canonical_vocabulary_<domain>.json` | the same files, with noise clusters removed |
| | `topics/build_canonical_map.py` | `bertopic_v4/<domain>/` | `canonical_topic_map_v4.json`, `canonical_topic_summary_v4.txt` |
| | `topics/build_final_dataset.py` | the map, `cluster_posts_v4.csv`, `final_corpus_preprocessed.csv` | `final_dataset_v4.csv` |
| | `topics/qa_final_dataset.py` | `final_dataset_v4.csv` | pass, warn or fail per check; exit status |
| 4. Aspects | `aspects/extract_aspects_by_topic.py` | `final_dataset_v4.csv` | `by_topic/<domain>/<topic>.json` |
| | `aspects/extract_aspects_by_audience.py` | `final_dataset_v4.csv` | `by_audience/<audience>.json` |
| | `aspects/extract_aspects_by_audience_topic.py` | `final_dataset_v4.csv` | `by_audience_topic/<audience>/<topic>.json` |
| | `aspects/consolidate_domain_vocabularies.py` | `by_topic/` | `by_domain/<domain>.json` |
| | `aspects/build_vocabulary_payload.py` | `by_domain/`, `by_audience/`, `by_audience_topic/` | `vocabulary_payload_v4.json` |
| | `aspects/pass3_score_posts.py` | `final_dataset_v4.csv`, `by_domain/` | `pass3_domain_attributions_v4.csv` |
| | `aspects/pass3_score_posts_audience.py` | `final_dataset_v4.csv`, `by_audience/` | `pass3_audience_attributions_v4.csv` |
| 5. Style | `style/build_stylometry.py` | `final_dataset_v4.csv` | `stylo_*.parquet`, `stylo_*.json`, `stylo_checks.txt` |
| | `style/build_pos_layer.py` | `stylo_cache_cols.parquet` | `stylo_pos_unique.parquet` |
| | `style/build_filter_layer.py` | `stylo_cache_cols.parquet` | `stylo_row_flags.parquet`, `stylo_filter_summary.txt` |

The style scripts run in three steps: `build_stylometry.py` once to write the column cache,
then `build_pos_layer.py` and `build_filter_layer.py`, then `build_stylometry.py --reuse --filter`
to attach both layers.

## Working directory

The scripts use relative paths and expect one working directory that holds the stage
outputs side by side, with the aspect scripts run from an `aspects_v4/` subdirectory of it
(they read `../final_dataset_v4.csv`).

Two scripts differ: `name_topic_clusters.py` and `prune_noise_clusters.py` resolve
`bertopic_v4/` relative to their own file location, not the current directory.

## Models and settings

| Step | Model | Settings fixed in the script |
|---|---|---|
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | seed 42 |
| Dimensionality reduction | cuML UMAP | `n_components=5`, `n_neighbors=15`, cosine |
| Clustering | cuML HDBSCAN, per domain (CPU `hdbscan` for domains above 900,000 posts) | `min_cluster_size` 50 (15 for Professional Services); outlier reassignment threshold 0.35 |
| Cluster naming | `claude-sonnet-5-5` | 10 representative posts per cluster, full text |
| Canonical map | `claude-sonnet-4-6` | embedding gate at cosine 0.75; 10 posts per cluster for confirmation |
| Aspect extraction and consolidation | `gpt-5.6-terra` | an evenly spaced sample of up to 300 posts per topic, 869 per audience, 200 per audience-topic cell (cells present on all four platforms with at least 10 posts) |
| Aspect scoring (Pass 3) | `gpt-5.6-luna` | `reasoning_effort` none, token log-probabilities returned |
| Part-of-speech layer | spaCy `en_core_web_sm` | tagger and dependency parser |
| Language vote | fastText `lid.176`, `py3langid`, `pycld2` | majority of three |

The stylometric suite itself uses no model and no API.

## Environment

| Variable | Used by |
|---|---|
| `AZURE_CLAUDE_API_KEY`, `AZURE_CLAUDE_BASE_URL` | `name_topic_clusters.py`, `build_canonical_map.py` |
| `OPENAI_API_KEY` | the six aspect extraction, consolidation and scoring scripts |

Python packages, by stage:

- Ingest: `requests`
- Preprocess: `pandas`
- Topics: `pandas`, `numpy`, `sentence-transformers`, `bertopic`, `cuml` (GPU), `joblib`, `anthropic`
- Aspects: `aiohttp`, `scipy`
- Style: `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `spacy`, `joblib`,
  `fasttext-predict`, `py3langid`, `pycld2` (or `langdetect`)

## Manual step

Topic normalisation includes one step that is not automated. `name_topic_clusters.py` lists
the clusters it named with low confidence. One author read those clusters, and the name and
reasoning patterns in `prune_noise_clusters.py` record which of them were judged to be noise.
The script applies that list; it does not discover noise on its own.

## Notes

- `download-links.csv` holds time-limited download URLs and is not part of this repository.
- `qa_final_dataset.py` is written for the released corpus: it warns when the row count is not
  4,456,422 and fails unless there are exactly 29 subpopulations and 4 platforms.
- Version suffixes in data file names (`_v4`) are part of the released file names that the
  harness reads, and are kept.
- The cluster-naming, canonical-map and aspect stages call language models and are not
  deterministic. Rerunning them will not reproduce the released labels exactly.
