"""
download_from_links.py
----------------------
Downloads all gzipped CSVs from download-links.csv
and decompresses them.

Reads: download-links.csv (in same directory)
Output:
  downloads/        -- raw .csv.gz files
  raw_corpus/       -- decompressed per-room CSVs

Run from: the directory containing download-links.csv
"""
import csv, os, sys, io, gzip, shutil, re, requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

csv.field_size_limit(10_000_000)

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

LINKS_FILE   = 'download-links.csv'
DOWNLOAD_DIR = 'downloads'
RAW_DIR      = 'raw_corpus'
OUT_FILE     = 'final_corpus_raw.csv'
WORKERS      = 8   # parallel downloads

PRINT_LOCK = Lock()

def log(msg):
    with PRINT_LOCK:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

# --- Load download links ---
log(f"Loading {LINKS_FILE} ...")
# Auto-detect delimiter
with open(LINKS_FILE, encoding='utf-8-sig') as f:
    sample = f.read(2048)
dialect = csv.Sniffer().sniff(sample)
log(f"Detected delimiter: {repr(dialect.delimiter)}")

rooms = []
with open(LINKS_FILE, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f, dialect=dialect)
    log(f"Columns: {reader.fieldnames}")
    for row in reader:
        rooms.append({
            'slug':         row['slug'].strip(),
            'room_id':      row['room_id'].strip(),
            'signals':      int(row['signals'].strip()),
            'url':          row['download_url'].strip(),
            's3_key':       row['s3_key'].strip(),
        })

# Derive platform and audience_type from slug
def parse_slug(slug):
    for plat in ['reddit', 'linkedin', 'quora', 'twitter']:
        if slug.endswith(f'-{plat}'):
            aud = slug[:-len(f'-{plat}')]
            return aud.replace('-', ' ').title(), plat
    return slug.replace('-', ' ').title(), 'unknown'

for r in rooms:
    r['audience_type'], r['platform'] = parse_slug(r['slug'])

total_signals = sum(r['signals'] for r in rooms)
log(f"Rooms: {len(rooms)}  |  Total signals: {total_signals:,}")
print()

# --- Download function ---
def download_room(room):
    slug    = room['slug']
    url     = room['url']
    gz_path = os.path.join(DOWNLOAD_DIR, f"{slug}.csv.gz")
    csv_path = os.path.join(RAW_DIR, f"{slug}.csv")

    # Skip if already decompressed
    if os.path.exists(csv_path):
        n = sum(1 for _ in open(csv_path, encoding='utf-8', errors='replace')) - 1
        log(f"SKIP {slug:<45} already done ({n:,} rows)")
        return slug, n, True

    # Download if not already cached
    if not os.path.exists(gz_path):
        try:
            resp = requests.get(url, stream=True, timeout=120)
            resp.raise_for_status()
            with open(gz_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024*1024):
                    f.write(chunk)
        except Exception as e:
            log(f"ERROR downloading {slug}: {e}")
            return slug, 0, False

    # Decompress
    try:
        with gzip.open(gz_path, 'rt', encoding='utf-8', errors='replace') as fin:
            with open(csv_path, 'w', encoding='utf-8', newline='') as fout:
                shutil.copyfileobj(fin, fout)
    except Exception as e:
        log(f"ERROR decompressing {slug}: {e}")
        return slug, 0, False

    n = sum(1 for _ in open(csv_path, encoding='utf-8', errors='replace')) - 1
    log(f"DONE {slug:<45} {n:,} rows")
    return slug, n, True

# --- Run downloads ---
log(f"Downloading {len(rooms)} rooms with {WORKERS} workers ...")
results = {}
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futures = {ex.submit(download_room, r): r for r in rooms}
    for future in as_completed(futures):
        slug, n, ok = future.result()
        results[slug] = {'n': n, 'ok': ok}

print()
log("All downloads complete.")

# --- Summary ---
done    = sum(1 for r in results.values() if r['ok'])
failed  = sum(1 for r in results.values() if not r['ok'])
log(f"")
log(f"Downloads complete: {done} succeeded, {failed} failed")
if failed:
    log(f"Rerun to retry failed downloads -- completed files are skipped.")
log(f"Next step: python extract_signals.py")
