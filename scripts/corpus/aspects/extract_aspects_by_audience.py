"""
extract_aspects_by_audience.py
------------------------------
Pass 1+2 aspect extraction -- AUDIENCE LEVEL.
Direct async API -- no batch, full concurrency.
29 audiences -- completes in under 2 minutes.

Run from: the aspects_v4/ working directory
Input:    ../final_dataset_v4.csv
Output:   by_audience/<safe_audience>.json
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

MAX_POSTS      = 869
MAX_TOKENS_P1  = 4096
MAX_TOKENS_P2  = 512
CONCURRENCY    = 200

INPUT_CSV  = Path("..") / "final_dataset_v4.csv"
OUTPUT_DIR = Path("by_audience")

csv.field_size_limit(10_000_000)

PASS1_SYSTEM = """You are an expert analyst of professional online discourse.
Your task is to identify the evaluative dimensions -- called ASPECTS -- that a
specific professional audience uses when writing about anything in their domain.

An ASPECT is:
- An evaluative lens, not a subtopic. Never return subtopics.
- Strictly atomic. Each description must cover exactly one evaluative dimension.
  If you can write two separate descriptions capturing distinct real things,
  it is two aspects -- write only the more heavily represented one.
- Cross-cutting across topics -- the audience should invoke it across many
  different subjects they write about.
- Latent -- must not name any technology, product, company, or named entity.

Write each aspect as a single full sentence. Return a JSON array of description
strings and nothing else."""

PASS1_USER_TMPL = """Audience: {audience}

Below are {n_posts} posts written by members of this professional audience
across various topics and platforms. Identify the evaluative dimensions
(aspects) they consistently invoke regardless of topic.

Return 8 to 20 aspects as a JSON array of full-sentence descriptions.

--- POSTS ---
{posts_block}"""

PASS2_SYSTEM = """You produce short atomic labels for evaluative dimensions.
2-to-5-word lowercase label. No punctuation.
If two distinct dimensions: [split] <label A> | <label B>
Return only the label."""

PASS2_USER_TMPL = "Description: {description}\n\nLabel:"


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


async def extract_audience(session, semaphore, audience, posts):
    out_path = OUTPUT_DIR / f"{safe_id(audience)}.json"
    if out_path.exists():
        print(f"  Skipping {audience} (already done)")
        return

    if len(posts) > MAX_POSTS:
        step = len(posts) / MAX_POSTS
        posts = [posts[int(i * step)] for i in range(MAX_POSTS)]

    posts_block = "\n\n".join(f"[Post {i+1}]\n{p}" for i, p in enumerate(posts))

    raw_p1 = await call_api(session, semaphore, PASS1_SYSTEM,
                            PASS1_USER_TMPL.format(audience=audience,
                                                   n_posts=len(posts),
                                                   posts_block=posts_block),
                            MAX_TOKENS_P1, label=f"P1:{audience[:40]}")
    descs = parse_p1(raw_p1)
    if not descs:
        print(f"  [SKIP] {audience}: P1 returned no descriptions")
        return

    async def label_one(desc, idx):
        raw = await call_api(session, semaphore, PASS2_SYSTEM,
                             PASS2_USER_TMPL.format(description=desc),
                             MAX_TOKENS_P2, label=f"P2:{audience[:30]}[{idx}]")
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
        "audience": audience, "n_posts": len(posts),
        "n_dimensions": len(dimensions), "dimensions": dimensions,
        "compound_flags": compound_flags,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Done: {audience} ({len(dimensions)} aspects)")


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {INPUT_CSV} ...")

    audience_posts: dict[str, list[str]] = defaultdict(list)
    with open(INPUT_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a = row.get("audience_type", "").strip()
            p = row.get("post_text", "").strip()
            if a and p:
                audience_posts[a].append(p)

    print(f"  {len(audience_posts)} audiences loaded")
    pending = [(a, p) for a, p in audience_posts.items()
               if not (OUTPUT_DIR / f"{safe_id(a)}.json").exists()]

    if not pending:
        print("All audiences already processed.")
        return

    print(f"  {len(pending)} audiences pending")
    semaphore = asyncio.Semaphore(CONCURRENCY)
    connector = aiohttp.TCPConnector(
        limit=CONCURRENCY + 20,
        limit_per_host=CONCURRENCY,
        ttl_dns_cache=300,
        keepalive_timeout=60,
        enable_cleanup_closed=True,
    )

    t0 = time.time()
    async with aiohttp.ClientSession(connector=connector) as session:
        await asyncio.gather(*[extract_audience(session, semaphore, a, p)
                                for a, p in pending])

    print(f"\n{'='*60}")
    print(f"AUDIENCE PASS 1+2 COMPLETE in {(time.time()-t0)/60:.1f} min")
    print(f"Next: python pass3_score_posts_audience.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
