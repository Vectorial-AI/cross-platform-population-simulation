"""
qa_final_dataset.py
-------------------
QA suite for final_dataset_v4.csv.
Streams in chunks -- does not load the full 4.4M rows into memory.

Checks:
  1.  File exists and is readable
  2.  Schema -- all 22 columns present, no extras
  3.  Zero empty post_text
  4.  Zero empty audience_type
  5.  Zero empty canonical_topic
  6.  Zero empty platform
  7.  Platform values -- only linkedin / reddit / quora / twitter
  8.  corpus_source -- all rows are 'v4'
  9.  cluster_id -- all numeric, no nulls
  10. Bilateral flags consistent (is_bilateral = n_platforms >= 2 etc.)
  11. Platform count columns non-negative integers
  12. post_id uniqueness -- no duplicates
  13. Subpopulation count -- exactly 29
  14. Platform count -- exactly 4
  15. Canonical topic count -- plausible range (>1000, <10000)
  16. Total post count -- matches expected 4,456,422
  17. profile_id population rate -- flag if < 50% (known gap for 6 subpopulations)
  20. Per-subpopulation: all 4 platforms present
  21. Per-subpopulation: bilateral cell count > 0
  22. No subpopulation has 100% missing profile_id unexpectedly
      (Startup Founder, Ux Designer, Venture Capitalist, Therapist, Ta Ra,
       Social Media Manager are expected 100% -- others should be < 15%)

Run from: the directory containing final_dataset_v4.csv
  python qa_final_dataset.py

Exits 0 if all checks pass or only WARNs.
Exits 1 if any FAIL.
"""

import csv, os, sys, io, time
from collections import defaultdict
from datetime import datetime

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

csv.field_size_limit(10_000_000)

IN_FILE  = 'final_dataset_v4.csv'
EXPECTED_ROWS = 4_456_422
CHUNK         = 200_000

EXPECTED_SCHEMA = [
    'post_id', 'audience_room_name', 'audience_type', 'platform', 'profile_id',
    'post_text', 'post_date', 'post_url', 'post_type', 'domain', 'corpus_source',
    'slug', 'canonical_topic', 'cluster_id',
    'n_platforms', 'is_bilateral', 'is_trilateral', 'is_quadrilateral',
    'platform_li_count', 'platform_rd_count', 'platform_qu_count', 'platform_tw_count',
]

VALID_PLATFORMS = {'linkedin', 'reddit', 'quora', 'twitter'}

# Subpopulations expected to have ~100% missing profile_id (raw-only rooms)
EXPECTED_MISSING = {
    'Startup Founder', 'Ux Designer', 'Venture Capitalist',
    'Therapist', 'Ta Ra', 'Social Media Manager',
}

results = []
fails   = 0
warns   = 0

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def PASS(n, msg):
    results.append(('PASS', n, msg))
    print(f"  PASS  {n}: {msg}")

def WARN(n, msg):
    global warns
    warns += 1
    results.append(('WARN', n, msg))
    print(f"  WARN  {n}: {msg}")

def FAIL(n, msg):
    global fails
    fails += 1
    results.append(('FAIL', n, msg))
    print(f"  FAIL  {n}: {msg}")

def banner(t):
    print(f"\n{'='*60}\n  {t}\n{'='*60}")

# --- Check 1: file exists ---
banner("CHECK 1: File exists")
if not os.path.exists(IN_FILE):
    FAIL(1, f"{IN_FILE} not found")
    print("\nFATAL: cannot continue without input file")
    sys.exit(1)
size_gb = os.path.getsize(IN_FILE) / 1e9
PASS(1, f"{IN_FILE} exists ({size_gb:.2f} GB)")

# --- Check 2: schema ---
banner("CHECK 2: Schema")
with open(IN_FILE, encoding='utf-8-sig') as f:
    header = next(csv.reader(f))

missing_cols = [c for c in EXPECTED_SCHEMA if c not in header]
extra_cols   = [c for c in header if c not in EXPECTED_SCHEMA]

if missing_cols:
    FAIL(2, f"Missing columns: {missing_cols}")
else:
    PASS(2, f"All 22 expected columns present")

if extra_cols:
    WARN(2, f"Unexpected extra columns: {extra_cols}")

# --- Stream through file collecting stats ---
banner("STREAMING CHECKS 3-22")
log(f"Streaming {IN_FILE} in chunks of {CHUNK:,} ...")

total_rows        = 0
empty_text        = 0
empty_audience    = 0
empty_topic       = 0
empty_platform    = 0
bad_platform      = 0
bad_corpus_source = 0
bad_cluster_id    = 0
flag_mismatch     = 0
negative_counts   = 0
seen_post_ids     = set()
duplicate_ids     = 0

audiences         = defaultdict(lambda: {
    'rows': 0, 'platforms': set(),
    'bilateral': 0, 'profile_id_missing': 0,
})
platforms_seen    = set()
topics_seen       = set()

t0 = time.time()

with open(IN_FILE, encoding='utf-8-sig', newline='') as f:
    reader  = csv.DictReader(f)
    chunk   = []
    for row in reader:
        chunk.append(row)
        if len(chunk) >= CHUNK:
            for r in chunk:
                total_rows += 1
                aud   = r.get('audience_type', '').strip()
                topic = r.get('canonical_topic', '').strip()
                plat  = r.get('platform', '').strip().lower()
                pid   = r.get('post_id', '').strip()
                text  = r.get('post_text', '').strip()

                if not text:             empty_text     += 1
                if not aud:              empty_audience += 1
                if not topic:            empty_topic    += 1
                if not plat:             empty_platform += 1
                if plat and plat not in VALID_PLATFORMS:
                    bad_platform += 1
                if r.get('corpus_source', '').strip() != 'v4':
                    bad_corpus_source += 1
                try:
                    int(float(r.get('cluster_id', '')))
                except (ValueError, TypeError):
                    bad_cluster_id += 1

                # Bilateral flag consistency
                try:
                    n_plat = int(float(r.get('n_platforms', 0)))
                    bil    = r.get('is_bilateral', '').strip() in ('True', 'true', '1')
                    tri    = r.get('is_trilateral', '').strip() in ('True', 'true', '1')
                    quad   = r.get('is_quadrilateral', '').strip() in ('True', 'true', '1')
                    if bil != (n_plat >= 2): flag_mismatch += 1
                    if tri != (n_plat >= 3): flag_mismatch += 1
                    if quad != (n_plat == 4): flag_mismatch += 1
                except (ValueError, TypeError):
                    flag_mismatch += 1

                # Platform counts non-negative
                for col in ('platform_li_count', 'platform_rd_count',
                            'platform_qu_count', 'platform_tw_count'):
                    try:
                        if int(float(r.get(col, 0))) < 0:
                            negative_counts += 1
                    except (ValueError, TypeError):
                        negative_counts += 1

                # post_id uniqueness
                if pid in seen_post_ids:
                    duplicate_ids += 1
                else:
                    seen_post_ids.add(pid)

                # Per-audience stats
                a = audiences[aud]
                a['rows'] += 1
                a['platforms'].add(plat)
                if r.get('is_bilateral', '').strip() in ('True', 'true', '1'):
                    a['bilateral'] += 1
                if not r.get('profile_id', '').strip():
                    a['profile_id_missing'] += 1

                platforms_seen.add(plat)
                if topic:
                    topics_seen.add(topic)

            chunk = []
            log(f"  {total_rows:,} rows [{time.time()-t0:.0f}s]")

    # Final partial chunk
    for r in chunk:
        total_rows += 1
        aud   = r.get('audience_type', '').strip()
        topic = r.get('canonical_topic', '').strip()
        plat  = r.get('platform', '').strip().lower()
        pid   = r.get('post_id', '').strip()
        text  = r.get('post_text', '').strip()
        if not text:  empty_text     += 1
        if not aud:   empty_audience += 1
        if not topic: empty_topic    += 1
        if not plat:  empty_platform += 1
        if plat and plat not in VALID_PLATFORMS: bad_platform += 1
        if r.get('corpus_source', '').strip() != 'v4': bad_corpus_source += 1
        try:
            int(float(r.get('cluster_id', '')))
        except (ValueError, TypeError):
            bad_cluster_id += 1
        if pid in seen_post_ids: duplicate_ids += 1
        else: seen_post_ids.add(pid)
        a = audiences[aud]
        a['rows'] += 1
        a['platforms'].add(plat)
        if r.get('is_bilateral', '').strip() in ('True', 'true', '1'):
            a['bilateral'] += 1
        if not r.get('profile_id', '').strip():
            a['profile_id_missing'] += 1
        platforms_seen.add(plat)
        if topic: topics_seen.add(topic)

log(f"Done streaming: {total_rows:,} rows in {time.time()-t0:.0f}s")

# --- Emit results ---
banner("RESULTS")

# 3-6: empty fields
if empty_text     == 0: PASS(3,  f"No empty post_text")
else:                   FAIL(3,  f"Empty post_text: {empty_text:,}")
if empty_audience == 0: PASS(4,  f"No empty audience_type")
else:                   FAIL(4,  f"Empty audience_type: {empty_audience:,}")
if empty_topic    == 0: PASS(5,  f"No empty canonical_topic")
else:                   FAIL(5,  f"Empty canonical_topic: {empty_topic:,}")
if empty_platform == 0: PASS(6,  f"No empty platform")
else:                   FAIL(6,  f"Empty platform: {empty_platform:,}")

# 7: platform values
if bad_platform == 0: PASS(7, f"All platform values valid {sorted(platforms_seen)}")
else:                 FAIL(7, f"Invalid platform values: {bad_platform:,} rows")

# 8: corpus_source
if bad_corpus_source == 0: PASS(8, "All rows corpus_source='v4'")
else:                      FAIL(8, f"Wrong corpus_source: {bad_corpus_source:,} rows")

# 9: cluster_id
if bad_cluster_id == 0: PASS(9, "All cluster_id values numeric")
else:                   FAIL(9, f"Non-numeric cluster_id: {bad_cluster_id:,} rows")

# 10: bilateral flags
if flag_mismatch == 0: PASS(10, "Bilateral/trilateral/quadrilateral flags consistent with n_platforms")
else:                  FAIL(10, f"Flag mismatches: {flag_mismatch:,} rows")

# 11: platform counts
if negative_counts == 0: PASS(11, "All platform_*_count values non-negative")
else:                    FAIL(11, f"Negative platform counts: {negative_counts:,} rows")

# 12: post_id uniqueness
if duplicate_ids == 0: PASS(12, f"All {total_rows:,} post_ids unique")
else:                  WARN(12, f"Duplicate post_ids: {duplicate_ids:,}")

# 13: subpopulation count
n_aud = len(audiences)
if n_aud == 29: PASS(13, f"Exactly 29 subpopulations")
else:           FAIL(13, f"Expected 29 subpopulations, got {n_aud}: {sorted(audiences.keys())}")

# 14: platform count
n_plat = len(platforms_seen)
if n_plat == 4: PASS(14, f"Exactly 4 platforms: {sorted(platforms_seen)}")
else:           FAIL(14, f"Expected 4 platforms, got {n_plat}: {sorted(platforms_seen)}")

# 15: topic count
n_topics = len(topics_seen)
if 1000 <= n_topics <= 10000: PASS(15, f"Canonical topic count plausible: {n_topics:,}")
else:                         FAIL(15, f"Canonical topic count out of range: {n_topics:,}")

# 16: total rows
if total_rows == EXPECTED_ROWS:
    PASS(16, f"Total rows: {total_rows:,}")
else:
    WARN(16, f"Total rows {total_rows:,} (expected {EXPECTED_ROWS:,}, diff {total_rows - EXPECTED_ROWS:+,})")

# 17-19: metadata population
profile_missing  = sum(a['profile_id_missing'] for a in audiences.values())
profile_pct      = 100 * profile_missing / max(total_rows, 1)
if profile_pct < 5:    PASS(17, f"profile_id population: {100 - profile_pct:.1f}%")
elif profile_pct < 35: WARN(17, f"profile_id missing for {profile_pct:.1f}% of rows (expected gap for 6 raw-only subpopulations)")
else:                  FAIL(17, f"profile_id missing for {profile_pct:.1f}% of rows -- unexpected")

# 20: all 4 platforms per subpopulation
banner("CHECK 20: All 4 platforms per subpopulation")
missing_plats = []
for aud, info in sorted(audiences.items()):
    missing = VALID_PLATFORMS - info['platforms']
    if missing:
        missing_plats.append((aud, missing))
        print(f"  WARN  {aud}: missing platforms {missing}")
if not missing_plats: PASS(20, "All 29 subpopulations have all 4 platforms")
else:                 WARN(20, f"{len(missing_plats)} subpopulations missing at least one platform")

# 21: bilateral cells per subpopulation
banner("CHECK 21: Bilateral posts per subpopulation")
no_bilateral = [aud for aud, info in audiences.items() if info['bilateral'] == 0]
if not no_bilateral: PASS(21, "All subpopulations have bilateral posts")
else:                FAIL(21, f"Subpopulations with 0 bilateral posts: {no_bilateral}")

# 22: profile_id gap only in expected subpopulations
banner("CHECK 22: profile_id gap by subpopulation")
unexpected_gaps = []
for aud, info in sorted(audiences.items()):
    pct = 100 * info['profile_id_missing'] / max(info['rows'], 1)
    if aud in EXPECTED_MISSING:
        print(f"  OK (expected)  {aud:<40} {pct:.1f}% missing profile_id")
    elif pct > 15:
        unexpected_gaps.append((aud, pct))
        print(f"  WARN  {aud:<40} {pct:.1f}% missing profile_id (unexpected)")
    else:
        print(f"  OK  {aud:<40} {pct:.1f}% missing profile_id")

if not unexpected_gaps: PASS(22, "profile_id gap confined to expected 6 raw-only subpopulations")
else:                   WARN(22, f"{len(unexpected_gaps)} unexpected subpopulations with >15% missing profile_id")

# --- Per-subpopulation summary ---
banner("PER-SUBPOPULATION SUMMARY")
print(f"  {'Subpopulation':<40} {'Posts':>9} {'Platforms':>9} {'Bilateral%':>11}")
print(f"  {'-'*73}")
for aud, info in sorted(audiences.items(), key=lambda x: x[0]):
    bil_pct = 100 * info['bilateral'] / max(info['rows'], 1)
    print(f"  {aud:<40} {info['rows']:>9,} {str(sorted(info['platforms']))!s:>9} {bil_pct:>10.1f}%")

# --- Final summary ---
banner("FINAL SUMMARY")
total_checks = len(results)
total_pass   = sum(1 for r in results if r[0] == 'PASS')
print(f"\n  TOTAL CHECKS: {total_checks}")
print(f"  PASS:  {total_pass}")
print(f"  WARN:  {warns}")
print(f"  FAIL:  {fails}")

if fails:
    print(f"\n  FAILURES:")
    for status, n, msg in results:
        if status == 'FAIL':
            print(f"    Check {n}: {msg}")

if warns:
    print(f"\n  WARNINGS:")
    for status, n, msg in results:
        if status == 'WARN':
            print(f"    Check {n}: {msg}")

print()
if fails == 0:
    print("  ALL CHECKS PASSED (or warned only)")
else:
    print(f"  {fails} CHECK(S) FAILED")

sys.exit(1 if fails else 0)
