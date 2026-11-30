"""
consolidate_domain_vocabularies.py
----------------------------------
Two-pass hierarchical consolidation.

Pass A (parallel): chunks of 150 raw labels -> ~30-50 aspects each, all domains in parallel
Pass B (sequential per domain): all Pass A outputs -> single final canonical 50-150 aspects
  If Pass B input > 400 aspects, runs intermediate passes until it fits one call.

Run from: the aspects_v4/ working directory
Input:    by_topic/<domain>/<topic>.json
Output:   by_domain/<domain>.json
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path

import aiohttp

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_BASE    = "https://api.openai.com/v1/chat/completions"
MODEL          = "gpt-5.6-terra"

CHUNK_A     = 150   # raw labels per Pass A chunk
CHUNK_B     = 400   # consolidated aspects per Pass B chunk
MAX_TOKENS_A = 8192   # Pass A: 150 -> ~40 aspects
MAX_TOKENS_B = 16384  # Pass B: ~400 -> ~100 aspects
CONCURRENCY  = 50    # conservative -- consolidation calls are large

INPUT_DIR  = Path("by_topic")
OUTPUT_DIR = Path("by_domain")

PASS_A_SYSTEM = """You are consolidating a list of evaluative dimension labels
from professional discourse into a compact canonical set.

Given a list of aspect labels with descriptions, merge those that describe the
same evaluative lens even if worded differently. Discard near-duplicates,
keeping the clearest label. Keep aspects that are genuinely distinct.

Target: reduce to roughly 20-40% of the input count.

Return a JSON array of objects:
{
  "label": "canonical 2-5 word lowercase label",
  "description": "single full sentence describing what is evaluated"
}
Return the JSON array and nothing else."""

PASS_B_SYSTEM = """You are producing the final canonical vocabulary of evaluative
dimensions for a professional domain.

Given a list of already-consolidated aspect labels, perform a final merging pass.
Merge any remaining synonyms or near-duplicates. The result should be a compact,
high-quality vocabulary of 50-150 distinct evaluative dimensions that cover the
full range of the input without redundancy.

Return a JSON array of objects:
{
  "label": "canonical 2-5 word lowercase label",
  "description": "single full sentence describing what is evaluated"
}
Return the JSON array and nothing else."""

USER_TMPL = """Domain: {domain}

{n} aspects to consolidate:

{labels_block}"""


def safe_id(s):
    return re.sub(r"[^\w\-]", "_", s)[:60]


def parse_aspects(raw, label):
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        print(f"  [PARSE FAIL] {label} -- raw: {raw[:100]!r}")
        return []
    try:
        items = json.loads(m.group())
        return [i for i in items if isinstance(i, dict) and "label" in i]
    except json.JSONDecodeError:
        print(f"  [JSON FAIL] {label}")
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
                    timeout=aiohttp.ClientTimeout(total=300, connect=30)
                ) as resp:
                    if resp.status == 429:
                        wait = max(int(resp.headers.get("retry-after", 10)),
                                   2 ** (attempt + 1))
                        print(f"  [429] {label} waiting {wait}s")
                        await asyncio.sleep(wait)
                        continue
                    if resp.status != 200:
                        body = await resp.text()
                        print(f"  [HTTP {resp.status}] {label}: {body[:200]}")
                        await asyncio.sleep(2 ** (attempt + 1))
                        continue
                    data    = await resp.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    fr      = data["choices"][0].get("finish_reason")
                    if fr == "length":
                        print(f"  [TRUNCATED] {label} -- increase max_tokens")
                    return content
            except Exception as e:
                print(f"  [EXCEPTION {attempt+1}] {label}: {type(e).__name__}: {e}")
                await asyncio.sleep(2 ** (attempt + 1))
    print(f"  [FAILED] {label}")
    return ""


def make_labels_block(aspects):
    return "\n".join(f"{i+1}. [{a['label']}] -- {a.get('description','')}"
                     for i, a in enumerate(aspects))


async def consolidate_domain(session, semaphore, domain, raw_labels):
    out_path = OUTPUT_DIR / f"{safe_id(domain)}.json"
    if out_path.exists():
        print(f"  {domain}: already done, skipping")
        return

    # Exact dedup first
    seen, unique = set(), []
    for lbl in raw_labels:
        key = lbl["label"].strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(lbl)

    print(f"\n  {domain}: {len(raw_labels)} raw -> {len(unique)} unique")

    # --- Pass A: parallel chunk consolidation ---
    chunks_a = [unique[i:i+CHUNK_A] for i in range(0, len(unique), CHUNK_A)]
    print(f"    Pass A: {len(chunks_a)} chunks in parallel")

    async def run_chunk_a(chunk, idx):
        raw = await call_api(
            session, semaphore, PASS_A_SYSTEM,
            USER_TMPL.format(domain=domain, n=len(chunk),
                             labels_block=make_labels_block(chunk)),
            MAX_TOKENS_A, label=f"{domain} A[{idx+1}/{len(chunks_a)}]")
        return parse_aspects(raw, f"{domain} A[{idx+1}]")

    results_a = await asyncio.gather(*[run_chunk_a(c, i)
                                       for i, c in enumerate(chunks_a)])
    pass_a_out = [item for chunk in results_a for item in chunk]

    # Dedup pass A output by exact label
    seen, pass_a_deduped = set(), []
    for item in pass_a_out:
        key = item["label"].strip().lower()
        if key not in seen:
            seen.add(key)
            pass_a_deduped.append(item)

    print(f"    Pass A done: {len(unique)} -> {len(pass_a_deduped)} aspects")

    # --- Pass B: iterative reduction until single call ---
    current = pass_a_deduped
    pass_num = 0
    while len(current) > CHUNK_B:
        pass_num += 1
        chunks_b = [current[i:i+CHUNK_B] for i in range(0, len(current), CHUNK_B)]
        print(f"    Pass B{pass_num}: {len(current)} -> chunked into {len(chunks_b)}")

        async def run_chunk_b(chunk, idx, pn=pass_num):
            raw = await call_api(
                session, semaphore, PASS_B_SYSTEM,
                USER_TMPL.format(domain=domain, n=len(chunk),
                                 labels_block=make_labels_block(chunk)),
                MAX_TOKENS_B,
                label=f"{domain} B{pn}[{idx+1}/{len(chunks_b)}]")
            return parse_aspects(raw, f"{domain} B{pn}[{idx+1}]")

        results_b = await asyncio.gather(*[run_chunk_b(c, i)
                                           for i, c in enumerate(chunks_b)])
        current = [item for chunk in results_b for item in chunk]
        seen, deduped = set(), []
        for item in current:
            key = item["label"].strip().lower()
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        current = deduped
        print(f"    Pass B{pass_num} done: {len(current)} aspects")

    # Final single consolidation call
    print(f"    Final pass: {len(current)} aspects -> canonical vocabulary")
    raw_final = await call_api(
        session, semaphore, PASS_B_SYSTEM,
        USER_TMPL.format(domain=domain, n=len(current),
                         labels_block=make_labels_block(current)),
        MAX_TOKENS_B, label=f"{domain} FINAL")
    final = parse_aspects(raw_final, f"{domain} FINAL")

    # Fallback: if final call failed, use current
    if not final:
        print(f"    Final parse failed, using pre-final ({len(current)} aspects)")
        final = current

    out_path.write_text(json.dumps({
        "domain":    domain,
        "n_aspects": len(final),
        "aspects":   final,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [WRITTEN] {domain}: {len(final)} canonical aspects")


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    domain_dirs = [d for d in INPUT_DIR.iterdir() if d.is_dir()]
    if not domain_dirs:
        print("No topic output found.")
        return

    print(f"Found {len(domain_dirs)} domains -- running all in parallel")

    # Collect raw labels per domain
    domain_labels = {}
    for domain_dir in sorted(domain_dirs):
        domain = domain_dir.name
        if (OUTPUT_DIR / f"{safe_id(domain)}.json").exists():
            continue
        labels = []
        for fpath in domain_dir.glob("*.json"):
            data = json.loads(fpath.read_text(encoding="utf-8"))
            for dim in data.get("dimensions", []):
                labels.append({
                    "label":       dim["label"],
                    "description": dim.get("description", ""),
                })
        domain_labels[domain] = labels

    if not domain_labels:
        print("All domains already consolidated.")
        return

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
        await asyncio.gather(*[
            consolidate_domain(session, semaphore, domain, labels)
            for domain, labels in domain_labels.items()
        ])

    print(f"\n{'='*60}")
    print(f"CONSOLIDATION COMPLETE in {(time.time()-t0)/60:.1f} min")
    print(f"Output: {OUTPUT_DIR.resolve()}")
    print(f"Next: python pass3_score_posts.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
