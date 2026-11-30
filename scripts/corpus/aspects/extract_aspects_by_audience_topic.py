"""
extract_aspects_by_audience_topic.py
------------------------------------
Pass 1+2 aspect extraction -- AUDIENCE x TOPIC LEVEL.
Direct async API -- no batch, full concurrency.
Cells present on all four platforms with at least 10 posts.

Run from: the aspects_v4/ working directory
Input:    ../final_dataset_v4.csv
Output:   by_audience_topic/<safe_audience>/<safe_topic>.json
"""

import asyncio
import csv
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import aiohttp

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_BASE    = "https://api.openai.com/v1/chat/completions"
MODEL          = "gpt-5.6-terra"

MAX_POSTS      = 200   # cells are smaller -- no need for 869
MAX_TOKENS_P1  = 2048
MAX_TOKENS_P2  = 512
CONCURRENCY    = 200
MIN_POSTS      = 10    # skip cells below this

INPUT_CSV  = Path("..") / "final_dataset_v4.csv"
OUTPUT_DIR = Path("by_audience_topic")
PROGRESS_FILE = Path("axt_progress.txt")

csv.field_size_limit(10_000_000)

PASS1_SYSTEM = """You are an expert analyst of professional online discourse.
Identify the evaluative dimensions -- ASPECTS -- that a specific professional
audience uses when writing about a specific topic.

An ASPECT is:
- An evaluative lens, not a subtopic.
- Strictly atomic -- one dimension per description.
- Latent -- no named technologies, products, companies or entities.

Return 6 to 15 aspects as a JSON array of full-sentence descriptions.
Nothing else."""

PASS1_USER_TMPL = """Audience: {audience}
Topic: {topic}

{n_posts} posts by this audience about this topic:

--- POSTS ---
{posts_block}"""

PASS2_SYSTEM = """2-to-5-word lowercase label for an evaluative dimension.
No punctuation. If two distinct dimensions: [split] <A> | <B>
Return only the label."""

PASS2_USER_TMPL = "Description: {description}\n\nLabel:"


def safe_id(s):
    return re.sub(r"[^\w\-]", "_", s)[:60]


def fallback_label(description):
    text = re.sub(
        r"^authors?\s+(evaluate|assess|examine|consider)\s+(whether|how|if|the)?\s*",
        "", description.strip(), flags=re.IGNORECASE
    ).strip().lower()
    words = [w for w in re.split(r"[\s,.\-]+", text) if len(w) > 1][:4]
    return " ".join(words) if words else "unlabelled"


def parse_p1(raw):
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        return [str(i).strip() for i in json.loads(m.group()) if str(i).strip()]
    except json.JSONDecodeError:
        return []


async def call_api(session, semaphore, system, user, max_tokens, label=""):
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}",
               "Content-Type": "application/json"}
    payload = {"model": MODEL, "max_completion_tokens": max_tokens,
               "messages": [{"role": "system", "content": system},
                             {"role": "user",   "content": user}]}
    async with semaphore:
        for attempt in range(6):
            try:
                async with session.post(
                    OPENAI_BASE, headers=headers, json=payload,
                    timeout=aiohttp.ClientTimeout(total=600, connect=30)
                ) as resp:
                    if resp.status == 429:
                        wait = max(int(resp.headers.get("retry-after", 10)),
                                   5 * (attempt + 1))
                        print(f"  [429] {label} waiting {wait}s")
                        await asyncio.sleep(wait)
                        continue
                    if resp.status != 200:
                        body = await resp.text()
                        print(f"  [ERROR {resp.status}] {label}: {body[:200]}")
                        await asyncio.sleep(5 * (attempt + 1))
                        continue
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"  [EXCEPTION {attempt+1}] {label}: {e}")
                await asyncio.sleep(5 * (attempt + 1))
    return ""


async def extract_cell(session, semaphore, audience, topic, posts, progress_lock):
    out_path = OUTPUT_DIR / safe_id(audience) / f"{safe_id(topic)}.json"
    if out_path.exists():
        return

    if len(posts) > MAX_POSTS:
        step = len(posts) / MAX_POSTS
        posts = [posts[int(i * step)] for i in range(MAX_POSTS)]

    posts_block = "\n\n".join(f"[Post {i+1}]\n{p}" for i, p in enumerate(posts))
    label_prefix = f"{audience[:20]}x{topic[:20]}"

    raw_p1 = await call_api(session, semaphore, PASS1_SYSTEM,
                            PASS1_USER_TMPL.format(audience=audience, topic=topic,
                                                   n_posts=len(posts),
                                                   posts_block=posts_block),
                            MAX_TOKENS_P1, label=f"P1:{label_prefix}")
    descs = parse_p1(raw_p1)
    if not descs:
        return

    async def label_one(desc, idx):
        raw = await call_api(session, semaphore, PASS2_SYSTEM,
                             PASS2_USER_TMPL.format(description=desc),
                             MAX_TOKENS_P2, label=f"P2:{label_prefix}[{idx}]")
        return raw.strip().lower()

    labels = await asyncio.gather(*[label_one(d, i) for i, d in enumerate(descs)])

    dimensions, compound_flags = [], []
    for i, (desc, raw_lbl) in enumerate(zip(descs, labels)):
        if raw_lbl.startswith("[split]"):
            parts = [p.strip() for p in
                     raw_lbl.replace("[split]", "").strip().split("|") if p.strip()]
            compound_flags.append({"index": i, "description": desc, "split_into": parts})
            label = parts[0] if parts else fallback_label(desc)
        else:
            label = raw_lbl or fallback_label(desc)
        dimensions.append({"label": label, "description": desc})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "audience": audience, "topic": topic,
        "n_posts": len(posts), "n_dimensions": len(dimensions),
        "dimensions": dimensions, "compound_flags": compound_flags,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    async with progress_lock:
        with open(PROGRESS_FILE, "a", encoding="utf-8") as pf:
            pf.write(f"{safe_id(audience)}/{safe_id(topic)}\n")


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {INPUT_CSV} ...")

    cell_posts: dict[tuple, list[str]] = defaultdict(list)
    with open(INPUT_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a = row.get("audience_type", "").strip()
            t = row.get("canonical_topic", "").strip()
            p = row.get("post_text", "").strip()
            q = row.get("is_quadrilateral", "").strip().lower()
            if a and t and p and q in ("true", "1", "yes"):
                cell_posts[(a, t)].append(p)

    pending = [(a, t, p) for (a, t), p in cell_posts.items()
               if len(p) >= MIN_POSTS
               and not (OUTPUT_DIR / safe_id(a) / f"{safe_id(t)}.json").exists()]

    print(f"  {len(pending)} cells pending (>= {MIN_POSTS} posts, quadrilateral)")

    if not pending:
        print("All cells already processed.")
        return

    semaphore     = asyncio.Semaphore(CONCURRENCY)
    progress_lock = asyncio.Lock()
    connector     = aiohttp.TCPConnector(
        limit=CONCURRENCY + 20,
        limit_per_host=CONCURRENCY,
        ttl_dns_cache=300,
        keepalive_timeout=60,
        enable_cleanup_closed=True,
    )

    t0   = time.time()
    done = 0
    async with aiohttp.ClientSession(connector=connector) as session:
        # Stagger startup: feed tasks in batches of 4x CONCURRENCY
        # so the semaphore is fully primed before the full queue lands
        BATCH = CONCURRENCY * 4
        all_pending = list(pending)
        for batch_start in range(0, len(all_pending), BATCH):
            batch = all_pending[batch_start:batch_start + BATCH]
            tasks = [extract_cell(session, semaphore, a, t, p, progress_lock)
                     for a, t, p in batch]
            for coro in asyncio.as_completed(tasks):
                await coro
                done += 1
                if done % 100 == 0 or done == len(all_pending):
                    elapsed = time.time() - t0
                    rate    = done / elapsed * 60
                    eta     = (len(all_pending) - done) / (done / elapsed) if done else 0
                    print(f"  {done}/{len(all_pending)} cells done  "
                          f"({rate:.0f}/min  ETA {eta/60:.1f} min)")

    print(f"\n{'='*60}")
    print(f"AUDIENCE x TOPIC COMPLETE in {(time.time()-t0)/60:.1f} min")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
