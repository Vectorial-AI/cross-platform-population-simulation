"""
pass3_score_posts.py
--------------------
Pass 3 -- Post-level domain aspect scoring.
Direct async API -- gpt-5.6-luna, reasoning_effort=none, logprobs=true.
3000 concurrent requests.

Run from: the aspects_v4/ working directory
Input:    ../final_dataset_v4.csv
          by_domain/<domain>.json
Output:   pass3_domain_attributions_v4.csv
Progress: pass3_domain_scored_ids.txt  (one post_id per line, append-safe)
"""

import asyncio
import csv
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import aiohttp

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_BASE    = "https://api.openai.com/v1/chat/completions"
MODEL          = "gpt-5.6-luna"

CONCURRENCY    = 3000
MAX_TOKENS     = 512
BATCH          = CONCURRENCY * 2  # staggered startup

INPUT_CSV     = Path("..") / "final_dataset_v4.csv"
DOMAIN_DIR    = Path("by_domain")
OUTPUT_CSV    = Path("pass3_domain_attributions_v4.csv")
PROGRESS_FILE = Path("pass3_domain_scored_ids.txt")

csv.field_size_limit(10_000_000)

PASS3_SYSTEM = """You are classifying a professional social media post against
a fixed vocabulary of evaluative dimensions (aspects).

For each aspect in the vocabulary, decide: is this aspect PRESENT in this post?
An aspect is present if the author's evaluation or framing in the post invokes
that evaluative lens -- even implicitly.

Return ONLY the aspects that are PRESENT as a JSON array of label strings.
If no aspects are present, return an empty array [].
Return the JSON array and nothing else. No preamble, no explanation."""

PASS3_USER_TMPL = """Domain: {domain}

Aspect vocabulary:
{vocab_block}

Post:
{post_text}

Which aspects from the vocabulary are present in this post?
Return a JSON array of present aspect label strings."""


def build_vocab_block(aspects):
    return "\n".join(f"{i+1}. [{a['label']}] -- {a.get('description','')}"
                     for i, a in enumerate(aspects))


def parse_labels(raw):
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        return [str(i).strip().lower() for i in json.loads(m.group())
                if str(i).strip()]
    except json.JSONDecodeError:
        return []


def extract_confidence(choice, present_labels):
    try:
        lp = choice.get("logprobs", {}).get("content", [])
        if not lp:
            return {l: 1.0 for l in present_labels}
        mean_lp = sum(t["logprob"] for t in lp) / len(lp)
        conf = round(math.exp(mean_lp), 4)
        return {l: conf for l in present_labels}
    except Exception:
        return {l: 1.0 for l in present_labels}


async def score_post(session, semaphore, post, vocab_block,
                     writer, writer_lock, progress_file, scored_ids):
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}",
               "Content-Type": "application/json"}
    payload = {
        "model":                 MODEL,
        "max_completion_tokens": MAX_TOKENS,
        "reasoning_effort":      "none",
        "logprobs":              True,
        "top_logprobs":          1,
        "messages": [
            {"role": "system", "content": PASS3_SYSTEM},
            {"role": "user",   "content": PASS3_USER_TMPL.format(
                domain=post["domain"],
                vocab_block=vocab_block,
                post_text=post["post_text"],
            )},
        ],
    }

    async with semaphore:
        for attempt in range(6):
            try:
                async with session.post(
                    OPENAI_BASE, headers=headers, json=payload,
                    timeout=aiohttp.ClientTimeout(total=120, connect=60)
                ) as resp:
                    if resp.status == 429:
                        wait = max(int(resp.headers.get("retry-after", 10)),
                                   2 ** (attempt + 1))
                        await asyncio.sleep(wait)
                        continue
                    if resp.status != 200:
                        body = await resp.text()
                        print(f"  [ERROR {resp.status}] {post['post_id']}: {body[:150]}")
                        await asyncio.sleep(2 ** (attempt + 1))
                        continue
                    data   = await resp.json()
                    choice = data["choices"][0]
                    raw    = choice["message"]["content"].strip()
                    break
            except Exception as e:
                print(f"  [EXCEPTION {attempt+1}] {post['post_id']}: {type(e).__name__}: {e}")
                await asyncio.sleep(2 ** (attempt + 1))
        else:
            return  # failed all attempts, skip

    present      = parse_labels(raw)
    confs        = extract_confidence(choice, present)
    aspects_json = json.dumps([{"label": l, "confidence": confs.get(l, 1.0)}
                                for l in present])

    async with writer_lock:
        writer.writerow([post["post_id"], post["domain"], post["audience_type"],
                         post["canonical_topic"], post["platform"], aspects_json])
        progress_file.write(post["post_id"] + "\n")
        scored_ids.add(post["post_id"])


async def main():
    # Load vocabularies
    vocabs = {}
    for fpath in DOMAIN_DIR.glob("*.json"):
        data   = json.loads(fpath.read_text(encoding="utf-8"))
        domain = data.get("domain", fpath.stem)
        vocabs[domain] = build_vocab_block(data.get("aspects", []))
    if not vocabs:
        print("No domain vocabularies found. Run consolidate_domain_vocabularies.py first.")
        return
    print(f"  Loaded vocabularies for {len(vocabs)} domains")

    # Load progress
    scored_ids: set[str] = set()
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    scored_ids.add(line)
    print(f"  {len(scored_ids):,} posts already scored")

    # Load posts
    print(f"Loading {INPUT_CSV} ...")
    posts = []
    with open(INPUT_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid    = row.get("post_id", "").strip()
            domain = row.get("domain", "").strip()
            text   = row.get("post_text", "").strip()
            if not pid or not domain or not text:
                continue
            if pid in scored_ids:
                continue
            if domain not in vocabs:
                continue
            posts.append({
                "post_id":         pid,
                "domain":          domain,
                "audience_type":   row.get("audience_type", "").strip(),
                "canonical_topic": row.get("canonical_topic", "").strip(),
                "platform":        row.get("platform", "").strip(),
                "post_text":       text,
            })
    print(f"  {len(posts):,} posts to score")
    if not posts:
        print("All posts already scored.")
        return

    write_header = not OUTPUT_CSV.exists()
    out_f        = open(OUTPUT_CSV, "a", encoding="utf-8", newline="")
    writer       = csv.writer(out_f)
    if write_header:
        writer.writerow(["post_id", "domain", "audience_type",
                         "canonical_topic", "platform", "aspects_present"])

    pf           = open(PROGRESS_FILE, "a", encoding="utf-8")
    writer_lock  = asyncio.Lock()
    semaphore    = asyncio.Semaphore(CONCURRENCY)
    connector    = aiohttp.TCPConnector(
        limit=CONCURRENCY + 200,
        limit_per_host=CONCURRENCY,
        ttl_dns_cache=300,
        keepalive_timeout=60,
        enable_cleanup_closed=True,
    )

    t0   = time.time()
    done = 0
    total = len(posts)

    async with aiohttp.ClientSession(connector=connector) as session:
        for batch_start in range(0, total, BATCH):
            batch  = posts[batch_start:batch_start + BATCH]
            tasks  = [score_post(session, semaphore,
                                 p, vocabs[p["domain"]],
                                 writer, writer_lock, pf, scored_ids)
                      for p in batch]
            for coro in asyncio.as_completed(tasks):
                await coro
                done += 1
                if done % 5000 == 0 or done == total:
                    elapsed = time.time() - t0
                    rate    = done / elapsed * 60
                    eta     = (total - done) / (done / elapsed) if done else 0
                    out_f.flush()
                    ts = time.strftime("%H:%M:%S")
                    print(f"  [{ts}] {done:,}/{total:,} scored  "
                          f"({rate:.0f}/min  ETA {eta/60:.1f} min)")

    out_f.close()
    pf.close()
    print(f"\n{'='*60}")
    print(f"PASS 3 DOMAIN COMPLETE -- {done:,} posts scored")
    print(f"Output: {OUTPUT_CSV.resolve()}")
    print(f"Next: python pass3_score_posts_audience.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
