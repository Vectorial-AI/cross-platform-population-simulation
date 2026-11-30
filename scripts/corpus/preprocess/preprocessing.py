"""
preprocessing.py  --  Cross-Domain Transfer Corpus
---------------------------------------------------
Preprocessing filters, with the milestone filter scoped to short posts only.

Filters:
  F01  bot/automod patterns
  F02  url-only posts
  F03  too short (< 10 words)
  F04  non-english (char-ratio > 40% non-Latin)
  F05  within-profile exact duplicate
  F06  milestone announcement (< 80 words, non-comment only)
  F07  org/company post (kind == company_post)
  F08  cross-profile exact duplicate (MD5)
  F09  near-duplicate (first 100 chars)
  F10  link-title post
  F11  engagement-only (<=15 words)
  F12  job posting
  F13  blocked subreddit
  F14  deleted/removed reddit
  F15  spam/promotional

Input:  final_corpus_raw.csv
Output: final_corpus_preprocessed.csv
        filter_report.json
        filtered_samples.json  (up to 20 examples per filter, written each chunk)
"""

import re, sys, io, json, hashlib, os, warnings
import pandas as pd
from collections import defaultdict
from datetime import datetime

warnings.filterwarnings('ignore')

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

IN_FILE      = 'final_corpus_raw.csv'
OUT_FILE     = 'final_corpus_preprocessed.csv'
REPORT_FILE  = 'filter_report.json'
SAMPLES_FILE = 'filtered_samples.json'
CHUNK_SIZE   = 200_000
SAMPLE_LIMIT = 20

def log(msg=''):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)

# --- Patterns ---

URL_RE = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)

BOT_PAT = re.compile(
    r'(?i)(^i am a bot'
    r'|\*i am a bot\*'
    r'|action performed automatically'
    r'|if you have any questions.*message the mod'
    r'|^your (post|submission|comment) has been (removed|flagged)'
    r'|^this (post|thread) has been (locked|removed|archived)'
    r'|^moderator announcement'
    r'|^mod (note|announcement))'
)

MILESTONE_PAT = re.compile(
    r'(?i)((excited|thrilled|honored|humbled|proud|delighted) to (announce|share|join|start)'
    r'|i (am|have) (officially|recently|just) (joined|started|accepted|taken)'
    r'|happy to (announce|share|say) that i'
    r'|work (anniversary|anniversaries)'
    r'|\d+ (year|month)s? (at|with|anniversary)'
    r'|new role|new position|new chapter|new journey'
    r'|i (passed|earned|completed|obtained|received) (my|the) .{0,40}(certification|certificate|credential|exam|badge))'
)

JOB_PAT = re.compile(
    r'(?i)(we.re (hiring|looking for|seeking)'
    r'|(job|position|role|opening|opportunity) (available|open|posting)'
    r'|apply (now|today|here|at)'
    r'|(send|submit|email) (your |a )(resume|cv|application)'
    r'|click (the link|here) (to apply|to learn more)'
    r'|job (description|requirements|qualifications):'
    r'|(full.?time|part.?time|contract|freelance|remote) (position|role|opportunity)'
    r'|#hiring\b'
    r'|#(jobs?|careers?|recruitment|recruiter)\b)'
)

ENGAGEMENT_PAT = re.compile(
    r'(?i)^(congratulations?|congrats?|well done|great job|amazing|awesome'
    r'|fantastic|brilliant|thanks?|thank you|thx|ty|good luck|all the best'
    r'|best of luck|lol|lmao|haha|yes|no|agreed|same|this|exactly|indeed'
    r'|absolutely|follow(ed)?|following)[!\s.]*$'
)

SPAM_PAT = re.compile(
    r'(?i)(click here|sign up now|limited time offer|act now|buy now'
    r'|(dm me|inbox me|message me) (for|to) (more|details|info|price)'
    r'|\b(whatsapp|telegram)\b.{0,30}\+\d{7,})'
)

BLOCKED_SUBS = {
    'memes', 'dankmemes', 'funny', 'gaming', 'pics', 'gifs',
    'videos', 'aww', 'jokes', 'tifu',
}

def blocked_sub(url):
    m = re.search(r'reddit\.com/r/([^/]+)', str(url), re.IGNORECASE)
    return bool(m and m.group(1).lower() in BLOCKED_SUBS)

# --- Helpers ---

def combine_text(row):
    t = str(row.get('title', '') or '').strip()
    b = str(row.get('text',  '') or '').strip()
    if t and b:
        return f"{t}. {b}"
    return t or b

def non_latin_ratio(text):
    chars = [c for c in text if c.isalpha()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if ord(c) > 591) / len(chars)

# --- Sample collector ---

filter_samples = defaultdict(list)

def collect_samples(name, mask, chunk, texts):
    needed = SAMPLE_LIMIT - len(filter_samples[name])
    if needed <= 0 or not mask.any():
        return
    for idx in chunk.index[mask][:needed]:
        filter_samples[name].append({
            'platform': str(chunk.at[idx, 'platform']) if 'platform' in chunk.columns else '',
            'audience': str(chunk.at[idx, 'audience_type']) if 'audience_type' in chunk.columns else '',
            'text': str(texts.at[idx])[:300],
        })

def apply_filter(name, mask, keep, chunk, texts, counts):
    active = keep & mask
    counts[name] += int(active.sum())
    collect_samples(name, active, chunk, texts)
    return keep & ~mask

# --- Main ---

log("Cross-Domain Transfer Corpus -- Preprocessing")
log(f"Input:  {IN_FILE}")
log(f"Output: {OUT_FILE}")
log()

counts     = defaultdict(int)
seen_profile_texts = defaultdict(set)
seen_exact = set()
seen_near  = set()

header_written = False
rows_in  = 0
rows_out = 0

with open(OUT_FILE, 'w', encoding='utf-8', newline='') as fout:
    for chunk in pd.read_csv(
        IN_FILE,
        encoding='utf-8',
        chunksize=CHUNK_SIZE,
        dtype=str,
        on_bad_lines='skip',
    ):
        chunk    = chunk.fillna('')
        rows_in += len(chunk)

        texts    = chunk.apply(combine_text, axis=1).str.split().str[:400].str.join(' ')
        wc       = texts.str.split().str.len().fillna(0).astype(int)
        plat     = chunk['platform'].str.lower() if 'platform' in chunk.columns else pd.Series('', index=chunk.index)
        urls     = chunk['url'] if 'url' in chunk.columns else pd.Series('', index=chunk.index)
        kinds    = chunk['kind'].str.lower() if 'kind' in chunk.columns else pd.Series('post', index=chunk.index)
        pids     = chunk['profile_id'] if 'profile_id' in chunk.columns else pd.Series('', index=chunk.index)
        stripped = texts.apply(lambda t: URL_RE.sub('', t).strip())

        keep = pd.Series(True, index=chunk.index)

        # F01 bot/automod
        keep = apply_filter('f01_bot', texts.str.contains(BOT_PAT, na=False), keep, chunk, texts, counts)

        # F02 url-only
        keep = apply_filter('f02_url_only', stripped.str.len() < 10, keep, chunk, texts, counts)

        # F03 too short
        keep = apply_filter('f03_too_short', wc < 10, keep, chunk, texts, counts)

        # F04 non-english (char-ratio)
        keep = apply_filter('f04_non_english',
            texts.apply(non_latin_ratio) > 0.40,
            keep, chunk, texts, counts)

        # F05 within-profile exact dup
        wp_mask = pd.Series(False, index=chunk.index)
        for idx in chunk.index[keep]:
            pid  = pids.at[idx]
            norm = texts.at[idx].lower()
            key  = f"{plat.at[idx]}::{norm}"
            if key in seen_profile_texts[pid]:
                wp_mask.at[idx] = True
            else:
                seen_profile_texts[pid].add(key)
        keep = apply_filter('f05_within_profile_dup', wp_mask, keep, chunk, texts, counts)

        # F06 milestone -- scoped to short non-comments only
        keep = apply_filter('f06_milestone',
            (kinds != 'comment') & (wc < 80) & texts.str.contains(MILESTONE_PAT, na=False),
            keep, chunk, texts, counts)

        # F07 org post
        if 'kind' in chunk.columns:
            keep = apply_filter('f07_org_post', chunk['kind'] == 'company_post', keep, chunk, texts, counts)

        # F08 cross-profile exact dup
        norms  = texts.str.lower()
        hashes = norms.apply(lambda t: hashlib.md5(t.encode('utf-8', errors='replace')).hexdigest())
        keep = apply_filter('f08_exact_dup', hashes.isin(seen_exact), keep, chunk, texts, counts)
        seen_exact.update(hashes[keep].tolist())

        # F09 near-dup (first 100 chars)
        near_keys = norms.str[:100].str.strip()
        keep = apply_filter('f09_near_dup', near_keys.isin(seen_near), keep, chunk, texts, counts)
        seen_near.update(near_keys[keep].tolist())

        # F10 link-title
        keep = apply_filter('f10_link_title',
            urls.str.len().gt(0) & stripped.str.len().lt(40),
            keep, chunk, texts, counts)

        # F11 engagement-only
        keep = apply_filter('f11_engagement',
            (wc <= 15) & texts.str.contains(ENGAGEMENT_PAT, na=False),
            keep, chunk, texts, counts)

        # F12 job posting
        keep = apply_filter('f12_job_posting',
            (wc < 200) & texts.str.contains(JOB_PAT, na=False),
            keep, chunk, texts, counts)

        # F13 blocked subreddit
        keep = apply_filter('f13_blocked_sub',
            (plat == 'reddit') & urls.apply(blocked_sub),
            keep, chunk, texts, counts)

        # F14 deleted reddit
        keep = apply_filter('f14_deleted',
            (plat == 'reddit') & texts.str.strip().str.lower().isin(['[deleted]', '[removed]', '']),
            keep, chunk, texts, counts)

        # F15 spam
        keep = apply_filter('f15_spam',
            (wc < 100) & texts.str.contains(SPAM_PAT, na=False),
            keep, chunk, texts, counts)

        # Write
        out = chunk[keep]
        rows_out += len(out)
        if not out.empty:
            out.to_csv(fout, index=False, header=not header_written)
            header_written = True

        pct = 100 * rows_out / rows_in
        log(f"  {rows_in:,} in / {rows_out:,} out / {rows_in - rows_out:,} filtered  ({pct:.1f}% retained) ...")

        with open(SAMPLES_FILE, 'w', encoding='utf-8') as sf:
            json.dump(filter_samples, sf, ensure_ascii=False, indent=2)

# --- Final report ---

log()
log('=' * 60)
log('COMPLETE')
log(f"  Total in:  {rows_in:,}")
log(f"  Total out: {rows_out:,}  ({100 * rows_out / max(rows_in, 1):.1f}% retained)")
log()
log("Filter breakdown:")
for k, v in sorted(counts.items()):
    log(f"  {k:<35} {v:>8,}  ({100 * v / max(rows_in, 1):.1f}%)")

with open(REPORT_FILE, 'w') as f:
    json.dump({'rows_in': rows_in, 'rows_out': rows_out, 'filters': dict(counts)}, f, indent=2)
with open(SAMPLES_FILE, 'w', encoding='utf-8') as sf:
    json.dump(filter_samples, sf, ensure_ascii=False, indent=2)

log()
log(f"Output:  {OUT_FILE}")
log(f"Report:  {REPORT_FILE}")
log(f"Samples: {SAMPLES_FILE}")
log('=' * 60)
