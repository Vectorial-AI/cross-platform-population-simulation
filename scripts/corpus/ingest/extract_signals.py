"""
extract_signals.py
------------------
Reads the downloaded .csv.gz files, explodes signals_json into
one row per signal (post), and writes final_corpus_raw.csv.

Also extracts room-level traits from the room_meta row.

Output:
  final_corpus_raw.csv  -- one row per signal, all rooms combined
  raw_corpus/traits/    -- one JSON per room with traits

Run from: the directory containing downloads/
"""
import gzip, csv, json, os, sys, io, re
from datetime import datetime
from collections import defaultdict

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

csv.field_size_limit(10_000_000)

DOWNLOAD_DIR = 'downloads'
OUT_FILE     = 'final_corpus_raw.csv'
TRAITS_DIR   = os.path.join('raw_corpus', 'traits')

os.makedirs(TRAITS_DIR, exist_ok=True)

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# Output columns
FIELDS = [
    'post_id', 'audience_type', 'platform', 'room_id', 'room_name',
    'slug', 'profile_id', 'profile_name', 'job_title', 'current_company',
    'location', 'followers', 'signal_count',
    'kind', 'url', 'created_at', 'title', 'text',
    'likes', 'comments_count', 'shares',
]

# Load download-links.csv for slug -> audience_type mapping
def parse_slug(slug):
    for plat in ['reddit', 'linkedin', 'quora', 'twitter']:
        if slug.endswith(f'-{plat}'):
            aud = slug[:-len(f'-{plat}')]
            return aud.replace('-', ' ').title(), plat
    return slug.replace('-', ' ').title(), 'unknown'

links = {}
with open('download-links.csv', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        slug = row['slug'].strip()
        aud, plat = parse_slug(slug)
        links[slug] = {
            'slug':          slug,
            'room_id':       row['room_id'].strip(),
            'audience_type': aud,
            'platform':      plat,
            'signals':       int(row['signals'].strip()),
        }

log(f"Rooms to process: {len(links)}")
log(f"Expected signals: {sum(v['signals'] for v in links.values()):,}")

total_signals = 0
total_profiles = 0

with open(OUT_FILE, 'w', newline='', encoding='utf-8') as fout:
    writer = csv.DictWriter(fout, fieldnames=FIELDS, extrasaction='ignore')
    writer.writeheader()

    for slug, info in sorted(links.items()):
        gz_path  = os.path.join(DOWNLOAD_DIR, f"{slug}.csv.gz")
        csv_path = os.path.join('raw_corpus', f"{slug}.csv")

        if os.path.exists(gz_path):
            opener = lambda: gzip.open(gz_path, 'rt', encoding='utf-8', errors='replace')
        elif os.path.exists(csv_path):
            opener = lambda: open(csv_path, 'r', encoding='utf-8', errors='replace')
        else:
            log(f"  MISSING: {slug} (no gz or csv)")
            continue

        room_signals = 0
        room_profiles = 0
        traits_saved = False

        try:
            with opener() as f:
                reader = csv.DictReader(f)
                # Strip BOM
                reader.fieldnames = [c.lstrip('\ufeff')
                                     for c in (reader.fieldnames or [])]

                for row in reader:
                    row_type = row.get('row_type', '').strip()

                    # Room meta row -- extract and save traits
                    if row_type == 'room_meta' and not traits_saved:
                        traits = {}
                        for field in ['room_traits_json', 'room_group_summary',
                                      'room_tribes_json']:
                            val = row.get(field, '')
                            if val:
                                try:
                                    traits[field] = json.loads(val)
                                except Exception:
                                    traits[field] = val
                        traits['room_name']   = row.get('room_name', '')
                        traits['room_id']     = row.get('room_id', '')
                        traits['room_source'] = row.get('room_source', '')
                        traits_path = os.path.join(TRAITS_DIR, f"{slug}.json")
                        with open(traits_path, 'w', encoding='utf-8') as tf:
                            json.dump(traits, tf, ensure_ascii=False, indent=2)
                        traits_saved = True
                        continue

                    if row_type != 'profile':
                        continue

                    signals_json = row.get('signals_json', '').strip()
                    if not signals_json:
                        continue

                    try:
                        signals = json.loads(signals_json)
                    except Exception:
                        continue

                    if not isinstance(signals, list):
                        continue

                    room_profiles += 1
                    profile_id   = row.get('profile_id', '')
                    profile_name = row.get('profile_name', '') or row.get('display_name', '')
                    job_title    = row.get('job_title', '')
                    company      = row.get('current_company', '')
                    location     = row.get('location', '')
                    followers    = row.get('followers', '')
                    sig_count    = row.get('signal_count', '')

                    for sig in signals:
                        if sig.get('kind') not in ('post', 'comment', None):
                            pass  # include all signal kinds
                        out_row = {
                            'post_id':        sig.get('id', ''),
                            'audience_type':  info['audience_type'],
                            'platform':       info['platform'],
                            'room_id':        info['room_id'],
                            'room_name':      row.get('room_name') or info['slug'],
                            'slug':           slug,
                            'profile_id':     profile_id,
                            'profile_name':   profile_name,
                            'job_title':      job_title,
                            'current_company': company,
                            'location':       location,
                            'followers':      followers,
                            'signal_count':   sig_count,
                            'kind':           sig.get('kind', ''),
                            'url':            sig.get('url', ''),
                            'created_at':     sig.get('created_at', ''),
                            'title':          ' '.join((sig.get('title') or '').split())[:500],
                            'text':           ' '.join((sig.get('text') or '').split())[:2000],
                            'likes':          sig.get('likes', ''),
                            'comments_count': sig.get('comments_count', ''),
                            'shares':         sig.get('shares', ''),
                        }
                        writer.writerow(out_row)
                        room_signals += 1

        except Exception as e:
            log(f"  ERROR {slug}: {e}")
            continue

        total_signals  += room_signals
        total_profiles += room_profiles
        log(f"  {slug:<50} {room_signals:>8,} signals  {room_profiles:>5,} profiles")

log(f"")
log(f"DONE")
log(f"Total signals:   {total_signals:,}")
log(f"Total profiles:  {total_profiles:,}")
log(f"Output:          {OUT_FILE}")
log(f"Traits:          {TRAITS_DIR}/  ({len(os.listdir(TRAITS_DIR))} files)")
