"""
build_topic_clusters.py
-----------------------
Per-domain BERTopic topic clustering with cuML GPU-accelerated UMAP and HDBSCAN.

UMAP:   cuml.manifold.UMAP    (GPU, ~10-50x faster than CPU)
HDBSCAN: cuml.cluster.HDBSCAN  (GPU, ~10-100x faster than CPU)

Usage:
  python build_topic_clusters.py                          # all domains
  python build_topic_clusters.py "Technology & Engineering"  # one domain
  python build_topic_clusters.py --skip-existing          # skip completed

Requires: cuML (RAPIDS) importable in the active environment.

Run from: the directory containing final_corpus_preprocessed.csv
"""

import os, sys, json, time, random, joblib
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
from collections import Counter
from datetime import datetime
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from cuml.manifold import UMAP
from cuml.cluster import HDBSCAN

# Suppress third-party log noise
import logging
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("filelock").setLevel(logging.WARNING)

# --- Paths ---
INPUT_FILE = 'final_corpus_preprocessed.csv'
OUTPUT_DIR = 'bertopic_v4'

# --- Column names ---
COL_POST_ID  = 'post_id'
COL_SUBPOP   = 'audience_type'
COL_PLATFORM = 'platform'
COL_TEXT     = 'text'

# --- Settings ---
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
GLOBAL_SEED     = 42
BATCH_SIZE      = 2048

UMAP_PARAMS = dict(n_components=5, metric='cosine', n_neighbors=15)
# cuML UMAP does not support min_dist -- random_state passed as constructor arg

VALIDATED_SETTINGS = {
    'Technology & Engineering':    {'min_cluster_size': 50, 'min_samples': None},
    'Business & Entrepreneurship': {'min_cluster_size': 50, 'min_samples': None},
    'Healthcare':                  {'min_cluster_size': 50, 'min_samples': None},
    'Education & EdTech':          {'min_cluster_size': 50, 'min_samples': None},
    'Marketing & Growth':          {'min_cluster_size': 50, 'min_samples': None},
    'Finance & Investing':         {'min_cluster_size': 50, 'min_samples': None},
    'Professional Services':       {'min_cluster_size': 15, 'min_samples': None},
}

OUTLIER_THRESHOLD = 0.35

# --- Domain map ---
AUDIENCE_TO_DOMAIN = {
    'Full Stack Engineer':    'Technology & Engineering',
    'ML Engineer':            'Technology & Engineering',
    'Ml Engineer':            'Technology & Engineering',
    'CTO':                    'Technology & Engineering',
    'Cto':                    'Technology & Engineering',
    'Product Manager':        'Technology & Engineering',
    'UX Designer':            'Technology & Engineering',
    'Ux Designer':            'Technology & Engineering',
    'Business Analyst':       'Technology & Engineering',
    'Startup Founder':        'Business & Entrepreneurship',
    'Venture Capitalist':     'Business & Entrepreneurship',
    'Restaurant Owner':       'Business & Entrepreneurship',
    'E Commerce Merchant':    'Business & Entrepreneurship',
    'Doctor Physician':       'Healthcare',
    'Registered Nurse':       'Healthcare',
    'Therapist':              'Healthcare',
    'Dermatologist':          'Healthcare',
    'Family Caregiver':       'Healthcare',
    'K 12 Teacher':           'Education & EdTech',
    'Professor':              'Education & EdTech',
    'Instructional Designer': 'Education & EdTech',
    'Ta Ra':                  'Education & EdTech',
    'Marketing Manager':      'Marketing & Growth',
    'Content Creator':        'Marketing & Growth',
    'Growth Marketer':        'Marketing & Growth',
    'Social Media Manager':   'Marketing & Growth',
    'Financial Advisor':      'Finance & Investing',
    'Accountant Cpa':         'Finance & Investing',
    'B2B Sales':              'Finance & Investing',
    'Real Estate Agent':      'Finance & Investing',
    'First Responder':        'Professional Services',
    'Lawyer':                 'Professional Services',
}

# --- Helpers ---
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def banner(title):
    print(f"\n{'='*60}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'='*60}", flush=True)

# --- Parse args ---
skip_existing = '--skip-existing' in sys.argv
domain_filter = [a for a in sys.argv[1:] if not a.startswith('--')]

# --- Load corpus ---
banner("LOADING CORPUS")
log(f"Reading {INPUT_FILE} ...")
df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig', low_memory=False)
log(f"Loaded {len(df):,} rows")

before = len(df)
df = df[df[COL_TEXT].notna() & (df[COL_TEXT].str.strip() != '')]
if len(df) < before:
    log(f"Dropped {before - len(df):,} rows with empty text")

df['domain'] = df[COL_SUBPOP].map(AUDIENCE_TO_DOMAIN)
unmapped = df['domain'].isna()
if unmapped.sum() > 0:
    log(f"WARNING: {unmapped.sum():,} rows with unmapped audience_type (dropping):")
    for v, n in df.loc[unmapped, COL_SUBPOP].value_counts().items():
        log(f"  {v!r}: {n:,}")
    df = df[~unmapped].copy()

log(f"\nDomain distribution ({len(df):,} rows):")
for domain, grp in df.groupby('domain'):
    log(f"  {domain:<45} {len(grp):>8,} posts")

all_domains = sorted(df['domain'].unique().tolist())
run_domains = [d for d in all_domains if d in domain_filter] if domain_filter else all_domains

# --- Load embedding model ---
banner("LOADING EMBEDDING MODEL")
log(f"Model: {EMBEDDING_MODEL}")
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
model = SentenceTransformer(EMBEDDING_MODEL)
log("Model ready")

os.makedirs(OUTPUT_DIR, exist_ok=True)
results = []

# --- Per-domain run ---
for domain_idx, domain in enumerate(run_domains, 1):
    banner(f"DOMAIN {domain_idx}/{len(run_domains)}: {domain}")

    slug          = domain.replace(' ', '_').replace('&', 'and')
    domain_dir    = os.path.join(OUTPUT_DIR, slug)
    manifest_path = os.path.join(domain_dir, 'run_manifest.json')
    os.makedirs(domain_dir, exist_ok=True)

    if skip_existing and os.path.exists(manifest_path):
        log(f"Skipping -- already complete")
        with open(manifest_path) as f:
            results.append(json.load(f))
        continue

    settings = VALIDATED_SETTINGS.get(domain, {'min_cluster_size': 50, 'min_samples': None})
    mcs = settings['min_cluster_size']
    ms  = settings['min_samples']

    domain_df = df[df['domain'] == domain].reset_index(drop=True)
    texts     = domain_df[COL_TEXT].fillna('').tolist()
    n         = len(texts)
    log(f"{n:,} posts  |  min_cluster_size={mcs}  min_samples={ms}")

    if n < 10:
        log("Skipping -- too few posts")
        continue

    t_domain = time.time()

    # Checkpoint paths
    emb_path       = os.path.join(domain_dir, 'embeddings.npy')
    reduced_path   = os.path.join(domain_dir, 'reduced.npy')
    umap_path      = os.path.join(domain_dir, 'umap_model.joblib')
    hdbscan_path   = os.path.join(domain_dir, 'hdbscan_model.joblib')
    labels_raw_path= os.path.join(domain_dir, 'cluster_labels_raw.npy')
    labels_path    = os.path.join(domain_dir, 'cluster_labels.npy')

    # Step 1: Embed (checkpoint: embeddings.npy)
    if os.path.exists(emb_path):
        log("Step 1/4: Loading cached embeddings ...")
        embeddings = np.load(emb_path)
        if embeddings.shape[0] != n:
            log(f"          Cache mismatch ({embeddings.shape[0]} vs {n}) -- re-embedding")
            embeddings = None
        else:
            log(f"          Loaded {embeddings.shape}")
    else:
        embeddings = None

    if embeddings is None:
        log(f"Step 1/4: Embedding {n:,} posts (batch={BATCH_SIZE}) ...")
        t0 = time.time()
        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        np.save(emb_path, embeddings)
        log(f"          Done in {time.time()-t0:.0f}s  shape={embeddings.shape}  [saved]")

    # Step 2: cuML UMAP (checkpoint: reduced.npy + umap_model.joblib)
    if os.path.exists(reduced_path) and os.path.exists(umap_path):
        log("Step 2/4: Loading cached UMAP reduction ...")
        reduced    = np.load(reduced_path)
        umap_model = joblib.load(umap_path)
        if reduced.shape[0] != n:
            log(f"          Cache mismatch ({reduced.shape[0]} vs {n}) -- re-running UMAP")
            reduced = None
        else:
            log(f"          Loaded {reduced.shape}")
    else:
        reduced = None

    if reduced is None:
        log("Step 2/4: UMAP (cuML GPU) ...")
        t0 = time.time()
        random.seed(GLOBAL_SEED)
        np.random.seed(GLOBAL_SEED)
        umap_model = UMAP(random_state=GLOBAL_SEED, **UMAP_PARAMS)
        reduced    = np.array(umap_model.fit_transform(embeddings)).astype(np.float64)
        np.save(reduced_path, reduced)
        joblib.dump(umap_model, umap_path)
        log(f"          Done in {time.time()-t0:.0f}s  [saved]")

    # Step 3: cuML HDBSCAN (checkpoint: cluster_labels_raw.npy + hdbscan_model.joblib)
    if os.path.exists(labels_raw_path) and os.path.exists(hdbscan_path):
        log("Step 3/4: Loading cached HDBSCAN labels ...")
        labels_raw    = np.load(labels_raw_path)
        hdbscan_model = joblib.load(hdbscan_path)
        if labels_raw.shape[0] != n:
            log(f"          Cache mismatch ({labels_raw.shape[0]} vs {n}) -- re-running HDBSCAN")
            labels_raw = None
        else:
            log(f"          Loaded {labels_raw.shape}")
    else:
        labels_raw = None

    if labels_raw is None:
        hdb_kwargs = dict(
            min_cluster_size=mcs,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
            gen_min_span_tree=True,
        )
        if ms is not None:
            hdb_kwargs['min_samples'] = ms
        # cuML HDBSCAN OOMs on very large domains (>1M points) -- fall back to CPU
        use_cpu_hdbscan = n > 900_000
        if use_cpu_hdbscan:
            import hdbscan as hdbscan_cpu
            log("Step 3/4: HDBSCAN (CPU fallback -- domain too large for cuML) ...")
            t0 = time.time()
            hdbscan_model = hdbscan_cpu.HDBSCAN(**hdb_kwargs)
        else:
            log("Step 3/4: HDBSCAN (cuML GPU) ...")
            t0 = time.time()
            hdbscan_model = HDBSCAN(**hdb_kwargs)
        labels_raw    = np.array(hdbscan_model.fit_predict(reduced))
        np.save(labels_raw_path, labels_raw)
        joblib.dump(hdbscan_model, hdbscan_path)
        log(f"          Done in {time.time()-t0:.0f}s  [saved]")
    else:
        hdb_kwargs = dict(
            min_cluster_size=mcs, metric='euclidean',
            cluster_selection_method='eom', prediction_data=True,
            gen_min_span_tree=True,
        )
        if ms is not None:
            hdb_kwargs['min_samples'] = ms

    n_clusters_raw = len(set(labels_raw)) - (1 if -1 in labels_raw else 0)
    n_outliers_raw = int((labels_raw == -1).sum())
    log(f"          Raw: {n_clusters_raw} clusters  {100*n_outliers_raw/n:.1f}% outliers")

    # Step 4: reduce_outliers (checkpoint: cluster_labels.npy)
    if os.path.exists(labels_path):
        log("Step 4/4: Loading cached final labels ...")
        labels = np.load(labels_path)
        if labels.shape[0] != n:
            log(f"          Cache mismatch ({labels.shape[0]} vs {n}) -- re-running reduce_outliers")
            labels = None
        else:
            log(f"          Loaded {labels.shape}")
    else:
        labels = None

    if labels is None:
        log(f"Step 4/4: reduce_outliers (threshold={OUTLIER_THRESHOLD}) ...")
        t0 = time.time()
        topic_model = BERTopic(
            embedding_model=model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            calculate_probabilities=False,
            verbose=False,
        )
        topics_raw, _ = topic_model.fit_transform(texts, embeddings=embeddings)
        new_topics    = topic_model.reduce_outliers(
            texts, topics_raw,
            strategy='embeddings',
            embeddings=embeddings,
            threshold=OUTLIER_THRESHOLD,
        )
        topic_model.update_topics(texts, topics=new_topics)
        labels = np.array(new_topics)
        np.save(labels_path, labels)
        log(f"          Done in {time.time()-t0:.0f}s  [saved]")

    # Diagnostics
    n_clusters   = len(set(labels)) - (1 if -1 in labels else 0)
    n_outliers   = int((labels == -1).sum())
    outlier_pct  = 100 * n_outliers / n
    label_counts = Counter(labels[labels != -1])
    largest_pct  = 100 * label_counts.most_common(1)[0][1] / n if label_counts else 0
    elapsed      = time.time() - t_domain

    log(f"Result:   {n_clusters} clusters  |  {outlier_pct:.1f}% outliers  |  "
        f"largest {largest_pct:.1f}%  |  {elapsed:.0f}s total")

    if largest_pct > 20:
        log(f"*** COLLAPSE WARNING: largest cluster {largest_pct:.1f}% ***")
    elif outlier_pct > 40:
        log(f"*** HIGH OUTLIER WARNING: {outlier_pct:.1f}% ***")
    else:
        log("Status:   OK")

    # Save cluster_posts_v4.csv
    domain_df['cluster_label'] = labels
    domain_df[[COL_POST_ID, COL_SUBPOP, COL_PLATFORM, COL_TEXT, 'domain', 'cluster_label']].rename(columns={
        COL_POST_ID:  'post_id',
        COL_SUBPOP:   'subpopulation',
        COL_PLATFORM: 'platform',
        COL_TEXT:     'post_text',
    }).to_csv(os.path.join(domain_dir, 'cluster_posts_v4.csv'), index=False, encoding='utf-8-sig')

    # Manifest
    manifest = {
        'domain': domain, 'timestamp': datetime.now().isoformat(),
        'n_posts': n, 'embedding_model': EMBEDDING_MODEL,
        'umap_params': UMAP_PARAMS, 'hdbscan_params': hdb_kwargs,
        'global_seed': GLOBAL_SEED,
        'n_clusters_raw': n_clusters_raw, 'n_outliers_raw': n_outliers_raw,
        'outlier_threshold': OUTLIER_THRESHOLD,
        'n_clusters': n_clusters, 'n_outliers': n_outliers,
        'outlier_pct': round(outlier_pct, 2),
        'largest_cluster_pct': round(largest_pct, 2),
        'collapse_warning': largest_pct > 20,
        'high_outlier_warning': outlier_pct > 40,
        'output_dir': domain_dir,
        'accelerator': 'cuML',
    }
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    results.append(manifest)
    log(f"Total: {elapsed:.0f}s")

# --- Final summary ---
banner("ALL DONE")
warnings = []
for r in results:
    status = "COLLAPSE" if r.get('collapse_warning') else \
             "HI-OUTLIER" if r.get('high_outlier_warning') else "OK"
    if status != "OK":
        warnings.append(r['domain'])
    log(f"{r['domain']:<35} {r['n_posts']:>8,} posts  "
        f"{r['n_clusters']:>4} clusters  "
        f"{r['outlier_pct']:>5.1f}% outliers  [{status}]")

if warnings:
    log(f"\nNeeds attention: {warnings}")
else:
    log("\nAll domains passed. Next: run name_topic_clusters.py")