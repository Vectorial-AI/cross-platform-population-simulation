"""
build_final_dataset.py
----------------------
Produces final_dataset_v4.csv.

Schema (22 columns):
  post_id, audience_room_name, audience_type, platform, profile_id,
  post_text, post_date, post_url, post_type, domain, corpus_source,
  slug, canonical_topic, cluster_id,
  n_platforms, is_bilateral, is_trilateral, is_quadrilateral,
  platform_li_count, platform_rd_count, platform_qu_count, platform_tw_count

Sources:
  canonical_topic_map_v4.json         -- canonical topic + exclusion flags
  bertopic_v4/{slug}/cluster_posts_v4.csv  -- post_id, subpopulation, platform,
                                             post_text, domain, cluster_label
  final_corpus_preprocessed.csv       -- post_id, room_name, slug, profile_id,
                                         created_at (-> post_date), url (-> post_url),
                                         kind (-> post_type)

Run from: the directory containing bertopic_v4/ and canonical_topic_map_v4.json
"""

import json, os, time
import pandas as pd
from datetime import datetime

# --- Config ---
MAP_FILE     = 'canonical_topic_map_v4.json'
PREPROCESSED = 'final_corpus_preprocessed.csv'
BERTOPIC_DIR = 'bertopic_v4'
OUTPUT_FILE  = 'final_dataset_v4.csv'
REPORT_FILE  = 'final_dataset_v4_report.txt'

PLATFORMS = ['linkedin', 'reddit', 'quora', 'twitter']

DOMAIN_SLUG = {
    'Business & Entrepreneurship': 'Business_and_Entrepreneurship',
    'Education & EdTech':          'Education_and_EdTech',
    'Finance & Investing':         'Finance_and_Investing',
    'Healthcare':                  'Healthcare',
    'Marketing & Growth':          'Marketing_and_Growth',
    'Professional Services':       'Professional_Services',
    'Technology & Engineering':    'Technology_and_Engineering',
}

OUTPUT_COLS = [
    'post_id', 'audience_room_name', 'audience_type', 'platform', 'profile_id',
    'post_text', 'post_date', 'post_url', 'post_type', 'domain', 'corpus_source',
    'slug', 'canonical_topic', 'cluster_id',
    'n_platforms', 'is_bilateral', 'is_trilateral', 'is_quadrilateral',
    'platform_li_count', 'platform_rd_count', 'platform_qu_count', 'platform_tw_count',
]

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def banner(title):
    print(f"\n{'='*60}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'='*60}", flush=True)

# --- Load canonical map ---
banner("LOADING CANONICAL MAP")
with open(MAP_FILE, encoding='utf-8') as f:
    cmap = json.load(f)

# Build flat lookup: (domain_display, cluster_id_int) -> canonical_topic
cluster_to_topic = {}
excluded_keys    = set()
for domain_display, clusters in cmap.items():
    for cid, v in clusters.items():
        key = (domain_display, int(cid))
        if v.get('excluded', False):
            excluded_keys.add(key)
        else:
            cluster_to_topic[key] = v['canonical_topic']

log(f"{len(cluster_to_topic):,} active mappings  |  {len(excluded_keys):,} excluded")

# --- Load and tag cluster posts per domain ---
banner("LOADING CLUSTER POSTS")
all_rows = []

for domain_display, slug in DOMAIN_SLUG.items():
    posts_path = os.path.join(BERTOPIC_DIR, slug, 'cluster_posts_v4.csv')
    if not os.path.exists(posts_path):
        log(f"MISSING: {posts_path} -- skipping {domain_display}")
        continue

    t0 = time.time()
    posts = pd.read_csv(posts_path, encoding='utf-8-sig', low_memory=False,
                        dtype={'cluster_label': 'Int64'})
    log(f"  {domain_display:<35} {len(posts):>8,} rows  [{time.time()-t0:.1f}s]")

    # Filter outliers (cluster_label == -1) and excluded clusters
    posts = posts[posts['cluster_label'].notna() & (posts['cluster_label'] != -1)].copy()

    # Map to canonical topic
    posts['_key']           = list(zip(
        [domain_display] * len(posts),
        posts['cluster_label'].astype(int),
    ))
    posts['canonical_topic'] = posts['_key'].map(cluster_to_topic)
    posts['cluster_id']      = posts['cluster_label']

    # Drop excluded and unmapped (should be 0 after prune, but guard anyway)
    before = len(posts)
    posts  = posts[posts['canonical_topic'].notna()].copy()
    if len(posts) < before:
        log(f"    Dropped {before - len(posts):,} rows with excluded/unmapped clusters")

    # Rename columns to release schema names
    posts = posts.rename(columns={
        'subpopulation': 'audience_type',
        # post_id, platform, post_text, domain already match
    })

    posts['corpus_source'] = 'v4'
    all_rows.append(posts[['post_id', 'audience_type', 'platform', 'post_text',
                            'domain', 'cluster_id', 'canonical_topic', 'corpus_source']])

df = pd.concat(all_rows, ignore_index=True)
df['platform'] = df['platform'].str.lower().str.strip()
log(f"\nTotal posts after topic mapping: {len(df):,}")

# --- Join metadata from preprocessed file ---
banner("JOINING PREPROCESSED METADATA")
log(f"Loading {PREPROCESSED} (this may take a minute) ...")

# We only need a few columns from the 7.6 GB file -- read in chunks
META_COLS = ['post_id', 'room_name', 'slug', 'profile_id', 'created_at', 'url', 'kind']
# Verify column existence on first 0 rows
head = pd.read_csv(PREPROCESSED, nrows=0, encoding='utf-8-sig')
available = [c for c in META_COLS if c in head.columns]
missing   = [c for c in META_COLS if c not in head.columns]
if missing:
    log(f"WARNING: columns missing from preprocessed file: {missing}")
    log(f"  Those fields will be empty in the output.")

# Build post_id -> metadata dict in chunks (avoids loading 7.6 GB at once)
meta = {}
t0 = time.time()
rows_read = 0
need_ids  = set(df['post_id'].astype(str))

for chunk in pd.read_csv(PREPROCESSED, usecols=available, dtype=str,
                          chunksize=500_000, encoding='utf-8-sig',
                          on_bad_lines='skip'):
    rows_read += len(chunk)
    chunk = chunk[chunk['post_id'].isin(need_ids)]
    for _, row in chunk.iterrows():
        pid = str(row['post_id'])
        if pid not in meta:
            meta[pid] = row.to_dict()
    if rows_read % 2_000_000 == 0:
        log(f"  ...{rows_read:,} rows scanned, {len(meta):,} matched")

log(f"  Done: {rows_read:,} rows scanned, {len(meta):,} post_ids matched  [{time.time()-t0:.1f}s]")
unmatched_ids = need_ids - set(meta.keys())
if unmatched_ids:
    log(f"  {len(unmatched_ids):,} post_ids not in preprocessed -- scanning final_corpus_raw.csv ...")
    RAW_FILE = 'final_corpus_raw.csv'
    RAW_META_COLS = ['post_id', 'room_name', 'slug', 'profile_id', 'created_at', 'url', 'kind']
    if os.path.exists(RAW_FILE):
        raw_head = pd.read_csv(RAW_FILE, nrows=0, encoding='utf-8-sig')
        raw_avail = [c for c in RAW_META_COLS if c in raw_head.columns]
        rows_raw = 0
        t_raw = time.time()
        for chunk in pd.read_csv(RAW_FILE, usecols=raw_avail, dtype=str,
                                  chunksize=500_000, encoding='utf-8-sig',
                                  on_bad_lines='skip'):
            rows_raw += len(chunk)
            chunk = chunk[chunk['post_id'].isin(unmatched_ids)]
            for _, row in chunk.iterrows():
                pid = str(row['post_id'])
                if pid not in meta:
                    meta[pid] = row.to_dict()
                    unmatched_ids.discard(pid)
            if rows_raw % 2_000_000 == 0:
                log(f"    ...{rows_raw:,} rows scanned, {len(unmatched_ids):,} still unmatched")
        log(f"  Raw scan done: {rows_raw:,} rows, {len(unmatched_ids):,} still unmatched  [{time.time()-t_raw:.1f}s]")
    else:
        log(f"  WARNING: {RAW_FILE} not found -- {len(unmatched_ids):,} posts will have empty metadata")
unmatched = len(need_ids) - len(meta)
if unmatched > 0:
    log(f"  WARNING: {unmatched:,} post_ids have no metadata after both scans")

# Build a metadata DataFrame and join -- fully vectorized, no lambdas
log("Building metadata lookup table ...")
meta_df = pd.DataFrame.from_dict(meta, orient='index')
meta_df.index.name = 'post_id'
meta_df = meta_df.rename(columns={
    'room_name':  'audience_room_name',
    'created_at': 'post_date',
    'url':        'post_url',
    'kind':       'post_type',
})
# Keep only the columns we need
keep_cols = [c for c in ['audience_room_name', 'slug', 'profile_id',
                          'post_date', 'post_url', 'post_type']
             if c in meta_df.columns]
meta_df = meta_df[keep_cols]

log(f"Joining {len(meta_df):,} metadata rows onto {len(df):,} posts ...")
df['post_id'] = df['post_id'].astype(str)
df = df.join(meta_df, on='post_id', how='left')

# Fill any columns that didn't exist in metadata with empty string
for col in ['audience_room_name', 'slug', 'profile_id', 'post_date', 'post_url', 'post_type']:
    if col not in df.columns:
        df[col] = ''
    else:
        df[col] = df[col].fillna('')

# Fill audience_room_name from slug if missing (slug is "startup-founder-linkedin" style)
missing_room = df['audience_room_name'].isna() | (df['audience_room_name'] == '')
if missing_room.sum() > 0:
    df.loc[missing_room, 'audience_room_name'] = df.loc[missing_room, 'slug']
    log(f"  Filled {missing_room.sum():,} audience_room_name from slug")

# --- Drop null audience_type (guard) ---
before = len(df)
df = df[df['audience_type'].notna() & (df['audience_type'].str.strip() != '')].copy()
if len(df) < before:
    log(f"Dropped {before - len(df):,} rows with null audience_type")

# --- Compute bilateral flags ---
banner("COMPUTING BILATERAL FLAGS")

cell_counts = df.groupby(
    ['audience_type', 'canonical_topic', 'platform']
).size().reset_index(name='n_posts')

cell_pivot = cell_counts.pivot_table(
    index=['audience_type', 'canonical_topic'],
    columns='platform',
    values='n_posts',
    fill_value=0,
).reset_index()

# Ensure all 4 platform columns exist
for p in PLATFORMS:
    if p not in cell_pivot.columns:
        cell_pivot[p] = 0

cell_pivot = cell_pivot.rename(columns={
    'linkedin': 'platform_li_count',
    'reddit':   'platform_rd_count',
    'quora':    'platform_qu_count',
    'twitter':  'platform_tw_count',
})

cell_pivot['n_platforms'] = (
    (cell_pivot['platform_li_count'] > 0).astype(int) +
    (cell_pivot['platform_rd_count'] > 0).astype(int) +
    (cell_pivot['platform_qu_count'] > 0).astype(int) +
    (cell_pivot['platform_tw_count'] > 0).astype(int)
)
cell_pivot['is_bilateral']     = cell_pivot['n_platforms'] >= 2
cell_pivot['is_trilateral']    = cell_pivot['n_platforms'] >= 3
cell_pivot['is_quadrilateral'] = cell_pivot['n_platforms'] == 4

log(f"Cell structure:")
log(f"  Total cells:            {len(cell_pivot):,}")
log(f"  Bilateral  (2+):        {cell_pivot['is_bilateral'].sum():,}")
log(f"  Trilateral (3+):        {cell_pivot['is_trilateral'].sum():,}")
log(f"  Quadrilateral (all 4):  {cell_pivot['is_quadrilateral'].sum():,}")

# Join flags back onto posts
df = df.merge(
    cell_pivot[[
        'audience_type', 'canonical_topic',
        'platform_li_count', 'platform_rd_count',
        'platform_qu_count', 'platform_tw_count',
        'n_platforms', 'is_bilateral', 'is_trilateral', 'is_quadrilateral',
    ]],
    on=['audience_type', 'canonical_topic'],
    how='left',
)

log(f"Posts in bilateral cells:     {df['is_bilateral'].sum():,}")
log(f"Posts in quadrilateral cells: {df['is_quadrilateral'].sum():,}")

# --- Write output ---
banner("WRITING OUTPUT")

# Ensure all output columns exist (fill missing with empty string)
for col in OUTPUT_COLS:
    if col not in df.columns:
        df[col] = ''

t0 = time.time()
df[OUTPUT_COLS].to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
log(f"Written: {OUTPUT_FILE}  ({len(df):,} rows)  [{time.time()-t0:.1f}s]")

# --- Report ---
lines = [
    'FINAL DATASET REPORT -- final_dataset_v4.csv',
    f'Generated: {datetime.now().isoformat()}',
    '',
    f'Total posts:                  {len(df):,}',
    f'Posts in bilateral cells:     {int(df["is_bilateral"].sum()):,}',
    f'Posts in trilateral cells:    {int(df["is_trilateral"].sum()):,}',
    f'Posts in quadrilateral cells: {int(df["is_quadrilateral"].sum()):,}',
    '',
    'Cell structure:',
    f'  Total cells:            {len(cell_pivot):,}',
    f'  Bilateral  (2+):        {int(cell_pivot["is_bilateral"].sum()):,}',
    f'  Trilateral (3+):        {int(cell_pivot["is_trilateral"].sum()):,}',
    f'  Quadrilateral (all 4):  {int(cell_pivot["is_quadrilateral"].sum()):,}',
    '',
    'Bilateral cells by min posts per platform:',
    f"  {'Min':>6} {'Bilateral':>10} {'Trilateral':>11} {'Quad':>6}",
    f"  {'-'*36}",
]

plat_count_cols = ['platform_li_count', 'platform_rd_count',
                   'platform_qu_count', 'platform_tw_count']
for thresh in [1, 5, 10, 25, 50, 100, 200, 500]:
    active_plat_counts = cell_pivot[plat_count_cols].copy()
    min_active = active_plat_counts.apply(
        lambda r: sorted([x for x in r if x > 0])[0]
        if (r > 0).sum() >= 2 else 0, axis=1)
    bil = (cell_pivot['is_bilateral']     & (min_active >= thresh)).sum()
    tri = (cell_pivot['is_trilateral']    & (min_active >= thresh)).sum()
    q   = (cell_pivot['is_quadrilateral'] & (min_active >= thresh)).sum()
    lines.append(f"  {f'>={thresh}':>6} {bil:>10,} {tri:>11,} {q:>6,}")

lines += ['', 'By audience type:']
for aud, grp in df.groupby('audience_type'):
    bil  = int(grp['is_bilateral'].sum())
    quad = int(grp['is_quadrilateral'].sum())
    lines.append(f'  {aud:<40} {len(grp):>8,} posts  '
                 f'{bil:>8,} bilateral  {quad:>6,} quad')

lines += ['', 'By platform:']
for plat, grp in df.groupby('platform'):
    lines.append(f'  {plat:<12} {len(grp):>8,}')

lines += ['', 'By domain:']
for domain, grp in df.groupby('domain'):
    lines.append(f'  {domain:<35} {len(grp):>8,}')

lines += [
    '',
    f'Unique audience types:    {df["audience_type"].nunique()}',
    f'Unique canonical topics:  {df["canonical_topic"].nunique()}',
    f'Unique platforms:         {df["platform"].nunique()}',
    '',
    'Schema: ' + ', '.join(OUTPUT_COLS),
]

with open(REPORT_FILE, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
log(f"Report: {REPORT_FILE}")

# --- Print key stats for copy-paste ---
banner("SUMMARY")
log(f"Posts:               {len(df):,}")
log(f"Audience types:      {df['audience_type'].nunique()}")
log(f"Canonical topics:    {df['canonical_topic'].nunique()}")
log(f"Platforms:           {sorted(df['platform'].unique().tolist())}")
log(f"Bilateral cells:     {int(cell_pivot['is_bilateral'].sum()):,}")
log(f"Quadrilateral cells: {int(cell_pivot['is_quadrilateral'].sum()):,}")
log(f"")
log(f"Next step: python qa_final_dataset.py")
