"""
extract_aspects_by_topic.py
---------------------------
Pass 1+2 aspect extraction -- TOPIC LEVEL.
Direct async API -- no batch, full concurrency.

Concurrency: 200 parallel requests
Resume: skips topics that already have output JSON files.
Retry: 429 rate limit responses back off and retry automatically.

Run from: the aspects_v4/ working directory
Input:    ../final_dataset_v4.csv
Output:   by_topic/<domain>/<topic>.json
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

OPENAI_API_KEY   = os.environ["OPENAI_API_KEY"]
OPENAI_BASE      = "https://api.openai.com/v1/chat/completions"
MODEL            = "gpt-5.6-terra"

MAX_POSTS        = 300
MAX_TOKENS_P1    = 4096
MAX_TOKENS_P2  = 512
CONCURRENCY      = 200

INPUT_CSV        = Path("..") / "final_dataset_v4.csv"
OUTPUT_DIR       = Path("by_topic")
PROGRESS_FILE    = Path("topic_progress.txt")   # written topics, one per line

csv.field_size_limit(10_000_000)

# --- Prompts ---

PASS1_SYSTEM = """You are an expert analyst of professional online discourse.
Your task is to identify the evaluative dimensions -- called ASPECTS -- that
professionals use when writing about a given topic.

An ASPECT is:
- An evaluative lens, not a subtopic. "Operational reliability" is an aspect.
  "PostgreSQL upgrade" is a subtopic. Never return subtopics.
- Strictly atomic. Each description must cover exactly one evaluative dimension.
  Test: if you can write two separate descriptions that each capture something
  real and distinct, it is two aspects -- write only the one more heavily
  represented in the posts and discard the other entirely. Never describe two
  dimensions in a single sentence even if they seem related.
  BAD: "Authors evaluate the reliability and resilience of cloud architectures."
  GOOD: "Authors evaluate whether cloud architectures remain available during
  unexpected failures."
- Cross-cutting. It should be applicable to posts beyond just this topic.
- Latent. It must not name any technology, product, company, or named entity.

Write each aspect as a single full sentence. Return a JSON array of description
strings and nothing else. No preamble, no markdown fences."""

PASS1_USER_TMPL = """Topic: {topic}
Domain: {domain}

Below are {n_posts} posts written by professionals about this topic.
These posts come from multiple platforms. Identify the evaluative dimensions
(aspects) that these professionals invoke when writing about this topic.

Return 8 to 20 aspects as a JSON array of full-sentence descriptions.

--- POSTS ---
{posts_block}"""

PASS2_SYSTEM = """You produce short atomic labels for evaluative dimensions.
Given a full-sentence description of an evaluative dimension, return a
2-to-5-word lowercase label that names it precisely.

Rules:
- Lowercase only, no punctuation
- If the description covers two distinct dimensions, flag it:
  [split] <label A> | <label B>
- Return only the label, nothing else"""

PASS2_USER_TMPL = "Description: {description}\n\nLabel:"

# --- Helpers ---

def safe_id(s: str) -> str:
    return re.sub(r"[^\w\-]", "_", s)[:60]


def fallback_label(description: str) -> str:
    text = re.sub(
        r"^authors?\s+(evaluate|assess|examine|consider)\s+(whether|how|if|the)?\s*",
        "", description.strip(), flags=re.IGNORECASE
    ).strip().lower()
    words = [w for w in re.split(r"[\s,.\-]+", text) if len(w) > 1][:4]
    return " ".join(words) if words else "unlabelled"


def parse_p1(raw: str) -> list[str]:
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group())
        return [str(i).strip() for i in items if str(i).strip()]
    except json.JSONDecodeError:
        return []


def sample_posts(posts: list[str], ceiling: int) -> list[str]:
    if len(posts) <= ceiling:
        return posts
    step = len(posts) / ceiling
    return [posts[int(i * step)] for i in range(ceiling)]


# --- API call with retry ---

async def call_api(session: aiohttp.ClientSession,
                   semaphore: asyncio.Semaphore,
                   system: str, user: str,
                   max_tokens: int,
                   label: str = "") -> str:
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":                 MODEL,
        "max_completion_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    }
    async with semaphore:
        for attempt in range(6):
            try:
                async with session.post(
                    OPENAI_BASE, headers=headers, json=payload,
                    timeout=aiohttp.ClientTimeout(total=600, connect=60)
                ) as resp:
                    if resp.status == 429:
                        retry_after = int(resp.headers.get("retry-after", 10))
                        wait = max(retry_after, 2 ** (attempt + 1))
                        print(f"  [429] {label} -- waiting {wait}s")
                        await asyncio.sleep(wait)
                        continue
                    if resp.status != 200:
                        body = await resp.text()
                        print(f"  [ERROR {resp.status}] {label}: {body[:200]}")
                        await asyncio.sleep(2 ** (attempt + 1))
                        continue
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"  [EXCEPTION attempt {attempt+1}] {label}: {type(e).__name__}: {e!r}")
                await asyncio.sleep(2 ** (attempt + 1))
    print(f"  [FAILED] {label}")
    return ""


# --- Per-topic extraction ---

async def extract_topic(session: aiohttp.ClientSession,
                        semaphore: asyncio.Semaphore,
                        domain: str, topic: str,
                        posts: list[str],
                        progress_lock: asyncio.Lock) -> None:
    out_path = OUTPUT_DIR / safe_id(domain) / f"{safe_id(topic)}.json"
    if out_path.exists():
        return

    posts = sample_posts(posts, MAX_POSTS)
    posts_block = "\n\n".join(f"[Post {i+1}]\n{p}" for i, p in enumerate(posts))

    # Pass 1
    raw_p1 = await call_api(
        session, semaphore, PASS1_SYSTEM,
        PASS1_USER_TMPL.format(topic=topic, domain=domain,
                               n_posts=len(posts), posts_block=posts_block),
        MAX_TOKENS_P1, label=f"P1:{topic[:40]}"
    )
    descs = parse_p1(raw_p1)
    if not descs:
        print(f"  [SKIP] {topic}: P1 returned no descriptions")
        return

    # Pass 2: all labels concurrently
    async def label_one(desc: str, idx: int) -> str:
        raw = await call_api(
            session, semaphore, PASS2_SYSTEM,
            PASS2_USER_TMPL.format(description=desc),
            MAX_TOKENS_P2, label=f"P2:{topic[:30]}[{idx}]"
        )
        return raw.strip().lower()

    labels = await asyncio.gather(*[label_one(d, i) for i, d in enumerate(descs)])

    dimensions     = []
    compound_flags = []
    for i, (desc, raw_lbl) in enumerate(zip(descs, labels)):
        if raw_lbl.startswith("[split]"):
            parts = [p.strip() for p in
                     raw_lbl.replace("[split]", "").strip().split("|")
                     if p.strip()]
            compound_flags.append({"index": i, "description": desc,
                                   "split_into": parts})
            label = parts[0] if parts else fallback_label(desc)
        else:
            label = raw_lbl or fallback_label(desc)
        dimensions.append({"label": label, "description": desc})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "topic":          topic,
        "domain":         domain,
        "n_posts":        len(posts),
        "n_dimensions":   len(dimensions),
        "dimensions":     dimensions,
        "compound_flags": compound_flags,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    async with progress_lock:
        with open(PROGRESS_FILE, "a", encoding="utf-8") as pf:
            pf.write(f"{safe_id(domain)}/{safe_id(topic)}\n")


# --- Main ---

async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {INPUT_CSV} ...")
    topic_data: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with open(INPUT_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            d = row.get("domain", "").strip()
            t = row.get("canonical_topic", "").strip()
            p = row.get("post_text", "").strip()
            if d and t and p:
                topic_data[d][t].append(p)

    total_topics = sum(len(v) for v in topic_data.values())
    print(f"  {len(topic_data)} domains, {total_topics} topics, "
          f"{sum(len(p) for d in topic_data.values() for p in d.values()):,} posts")

    # Build pending list -- skip already written
    pending = []
    for domain, topics in topic_data.items():
        for topic in topics:
            out = OUTPUT_DIR / safe_id(domain) / f"{safe_id(topic)}.json"
            if not out.exists():
                pending.append((domain, topic))

    if not pending:
        print("All topics already processed.")
        return

    print(f"\n{len(pending)} topics pending")
    print(f"Concurrency: {CONCURRENCY} parallel requests")

    semaphore      = asyncio.Semaphore(CONCURRENCY)
    progress_lock  = asyncio.Lock()
    connector      = aiohttp.TCPConnector(
        limit=CONCURRENCY + 20,
        limit_per_host=CONCURRENCY,  # all connections go to one host
        ttl_dns_cache=300,
        keepalive_timeout=60,        # reuse connections instead of opening new ones
        enable_cleanup_closed=True,
    )

    t0 = time.time()
    BATCH = CONCURRENCY * 4
    async with aiohttp.ClientSession(connector=connector) as session:
        done = 0
        for batch_start in range(0, len(pending), BATCH):
            batch = pending[batch_start:batch_start + BATCH]
            tasks = [
                extract_topic(session, semaphore, domain, topic,
                              topic_data[domain][topic], progress_lock)
                for domain, topic in batch
            ]
            for coro in asyncio.as_completed(tasks):
                await coro
                done += 1
                if done % 50 == 0 or done == len(pending):
                    elapsed = time.time() - t0
                    rate    = done / elapsed * 60
                    eta     = (len(pending) - done) / (done / elapsed) if done else 0
                    print(f"  {done}/{len(pending)} topics done  "
                          f"({rate:.0f}/min  ETA {eta/60:.1f} min)")

    elapsed = time.time() - t0
    written = sum(1 for d, t in pending
                  if (OUTPUT_DIR / safe_id(d) / f"{safe_id(t)}.json").exists())
    print(f"\n{'='*60}")
    print(f"TOPIC PASS 1+2 COMPLETE")
    print(f"  {written}/{len(pending)} topics written in {elapsed/60:.1f} min")
    print(f"  Output: {OUTPUT_DIR.resolve()}")
    print(f"  Next: python extract_aspects_by_audience.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
