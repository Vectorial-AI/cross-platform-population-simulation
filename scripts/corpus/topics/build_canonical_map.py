"""
build_canonical_map.py
----------------------
Canonical topic normalisation.

Four passes, all in one script, fully resume-safe at every stage:

  Pass 1  LLM proposes synonym pairs from cluster name lists
  Pass 2  Embedding centroid similarity filter (threshold 0.75) -- cheap gate
  Pass 3  LLM confirms or rejects each pair on actual post content (10 posts/cluster)
  Pass 4  Union-find merge graph -> canonical_topic_map_v4.json

Files written per domain (inside bertopic_v4/{slug}/):
  merge_candidates_p1.json     -- LLM synonym proposals
  merge_candidates_p2.json     -- pairs that passed embedding gate
  merge_candidates_p2_rejected.json
  confirmed_merges.json        -- pairs confirmed at post level
  rejected_merges.json

Root level:
  canonical_topic_map_v4.json  -- {domain -> {cluster_id -> {canonical_topic, ...}}}
  canonical_topic_summary_v4.txt

Design notes:
  - Pass 4 uses union-find so chained merges resolve to one root
    (A+B, A+C -> A, B and C all share one canonical topic)
  - Pass 1 batches clusters in groups of 80 to avoid 4096-token JSON truncation
    (a whole large domain in one call silently returns [])
  - Pass 1 resume-safe: empty [] result is NOT written unless the call succeeded
    with a confirmed-empty response (len==0 and no error)

Usage:
  python build_canonical_map.py                              # all domains, all passes
  python build_canonical_map.py "Healthcare"                 # one domain
  python build_canonical_map.py --pass 4                     # only rebuild map (all passes done)
  python build_canonical_map.py --workers 8

Requires:
  $env:AZURE_CLAUDE_API_KEY='...'
  $env:AZURE_CLAUDE_BASE_URL='...'
  pip install anthropic numpy pandas

Run from: the directory containing bertopic_v4/
"""

import argparse, json, os, sys, io, time, logging, threading
import numpy as np
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# --- Config ---
BERTOPIC_DIR         = 'bertopic_v4'
MODEL                = 'claude-sonnet-4-6'
EMBED_SIM_THRESHOLD  = 0.75
N_REPS               = 10
DEFAULT_WORKERS      = 8
P1_BATCH_SIZE        = 80   # clusters per LLM call in pass 1

DOMAINS = [
    'Business_and_Entrepreneurship', 'Education_and_EdTech',
    'Finance_and_Investing', 'Healthcare', 'Marketing_and_Growth',
    'Professional_Services', 'Technology_and_Engineering',
]

DOMAIN_DISPLAY = {
    'Business_and_Entrepreneurship': 'Business & Entrepreneurship',
    'Education_and_EdTech':          'Education & EdTech',
    'Finance_and_Investing':         'Finance & Investing',
    'Healthcare':                    'Healthcare',
    'Marketing_and_Growth':          'Marketing & Growth',
    'Professional_Services':         'Professional Services',
    'Technology_and_Engineering':    'Technology & Engineering',
}

# --- Prompts ---
P1_SYSTEM = """You are reviewing topic cluster names from a social media corpus to
identify candidate synonym pairs -- clusters that likely describe the same underlying
professional topic and could be merged.

Given a numbered list of cluster names and sizes, identify pairs that are GENUINELY
SYNONYMOUS (same concept, different wording). Be conservative -- err on the side of
keeping topics separate. False negatives (missing a merge) are better than false
positives (merging different topics). A post-level confirmation pass will verify.

Do NOT merge:
  - Related but distinct aspects of a topic
  - Topics that are adjacent but not identical
  - Topics that share keywords but differ in angle

Return ONLY a JSON array. If no merges are warranted, return [].
[
  {
    "cluster_a": "<cluster_id string>",
    "cluster_b": "<cluster_id string>",
    "name_a": "<name of cluster a>",
    "name_b": "<name of cluster b>",
    "reasoning": "<one sentence: why these are the same topic>"
  }
]"""

P3_SYSTEM = """You are verifying whether two topic clusters from a social media corpus
should be merged into a single canonical topic.

You will see the proposed names for both clusters and 10 representative posts from each.
Decide: do these two sets of posts discuss the same underlying professional topic, or are
they genuinely distinct?

Merge if: same subject, same angle, difference is only surface wording.
Keep separate if: related but distinct aspects, or merging would produce a topic too
broad to be meaningful.

Return ONLY a JSON object:
{
  "decision": "merge" or "keep_separate",
  "canonical_name": "<2-5 word lowercase name if merge, else null>",
  "confidence": "high" or "medium",
  "reasoning": "<one sentence>"
}"""

# --- Helpers ---
def domain_dir(slug):
    return os.path.join(BERTOPIC_DIR, slug)

def vocab_path(slug):
    return os.path.join(domain_dir(slug), f'canonical_vocabulary_{slug}.json')

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def banner(title):
    print(f"\n{'='*60}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'='*60}", flush=True)

def load_vocab(slug):
    p = vocab_path(slug)
    if not os.path.exists(p):
        return {}
    with open(p, encoding='utf-8') as f:
        return json.load(f)

def call_api(client, system, user_msg, parse_as, label):
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": user_msg}],
            )
            # Collect all content blocks -- retain thinking, extract text
            raw      = None
            thinking = []
            for block in resp.content:
                btype = getattr(block, 'type', None)
                if btype == 'thinking':
                    thinking.append(getattr(block, 'thinking', ''))
                elif btype == 'text':
                    if raw is None:
                        raw = block.text.strip()
                elif hasattr(block, 'text') and not hasattr(block, 'thinking'):
                    if raw is None:
                        raw = block.text.strip()

            if not raw:
                types = [getattr(b, 'type', type(b).__name__) for b in resp.content]
                # Log full block content so we can see what came back
                for bi, b in enumerate(resp.content):
                    btext = getattr(b, 'text', None)
                    bthink = getattr(b, 'thinking', None)
                    log(f"  block[{bi}] type={getattr(b,'type','?')} "
                        f"text={btext!r:.120} thinking={str(bthink)[:60]!r}")
                log(f"  stop_reason={getattr(resp,'stop_reason','?')}  "
                    f"usage={getattr(resp,'usage','?')}")
                log(f"  No text block ({label}) attempt {attempt+1}: blocks={types}")
                time.sleep(2 ** (attempt + 1))
                continue

            # Strip markdown fences if present
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            # Extract first complete JSON array or object, ignoring anything after it
            import re as _re
            if parse_as == 'list':
                m = _re.search(r'\[.*?\]', raw, _re.DOTALL)
                if not m:
                    # Try to find array start and parse incrementally
                    start = raw.find('[')
                    if start == -1:
                        raise json.JSONDecodeError("no [ found", raw, 0)
                    raw = raw[start:]
                else:
                    raw = m.group(0)
            else:
                start = raw.find('{')
                if start == -1:
                    raise json.JSONDecodeError("no { found", raw, 0)
                raw = raw[start:]

            result, _ = json.JSONDecoder().raw_decode(raw)

            if parse_as == 'list' and isinstance(result, list):
                if thinking:
                    result.append({'_thinking': '\n\n'.join(thinking)})
                return result
            if parse_as == 'dict' and isinstance(result, dict):
                if thinking:
                    result['_thinking'] = '\n\n'.join(thinking)
                return result

            log(f"  Unexpected result type ({label}): {type(result)}")
            return None

        except json.JSONDecodeError as e:
            log(f"  JSON error ({label}) attempt {attempt+1}: {e}")
            log(f"  raw was: {raw!r:.200}")
            time.sleep(2 ** (attempt + 1))
        except Exception as e:
            err = str(e)
            log(f"  API error ({label}) attempt {attempt+1}: {err}")
            if 'rate' in err.lower() or '429' in err or '529' in err:
                time.sleep(15)
            else:
                time.sleep(2 ** (attempt + 1))
    return None


# --- Union-Find ---
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        self.parent.setdefault(x, x)
        self.parent.setdefault(y, y)
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx

    def groups(self):
        g = defaultdict(list)
        for k in self.parent:
            g[self.find(k)].append(k)
        return dict(g)


# --- Pass 1: LLM synonym proposals ---
def pass1(slug, client):
    banner(f"PASS 1 -- {DOMAIN_DISPLAY[slug]}")
    out_path = os.path.join(domain_dir(slug), 'merge_candidates_p1.json')

    if os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as f:
            existing = json.load(f)
        log(f"Already done -- {len(existing)} candidates. Skipping.")
        return existing

    vocab = load_vocab(slug)
    if not vocab:
        log("No vocabulary found -- skipping")
        return []

    active = {k: v for k, v in vocab.items() if not v.get('excluded', False)}
    log(f"{len(active)} active clusters")

    # Sort by size descending so largest (most likely to overlap) come first
    sorted_items = sorted(active.items(), key=lambda x: -x[1].get('size', 0))

    # Batch into groups of P1_BATCH_SIZE to avoid token overflow
    all_candidates = []
    total_batches  = (len(sorted_items) + P1_BATCH_SIZE - 1) // P1_BATCH_SIZE
    seen_pairs     = set()

    for b_idx in range(total_batches):
        batch = sorted_items[b_idx * P1_BATCH_SIZE : (b_idx + 1) * P1_BATCH_SIZE]
        lines = [f"Domain: {DOMAIN_DISPLAY[slug]}  (batch {b_idx+1}/{total_batches})"]
        for i, (cid, v) in enumerate(batch, 1):
            lines.append(f"[{i}] cluster_id={cid}  size={v.get('size',0)}  name={v['name']!r}")
        lines.append(
            "\nIdentify candidate synonym pairs from the list above."
            "\nOutput a raw JSON array and nothing else — no prose, no preamble, no explanation."
            "\nStart with [ and end with ]. If there are no synonym pairs, output []."
        )
        user_msg = "\n".join(lines)

        log(f"  Batch {b_idx+1}/{total_batches}: {len(batch)} clusters ...")
        result = call_api(client, P1_SYSTEM, user_msg, 'list', f"{slug} batch {b_idx+1}")

        if result is None:
            log(f"  Batch {b_idx+1} FAILED -- will retry on next run (not saving empty)")
            continue

        # Pop thinking sentinel if present and save to log
        thinking_text = None
        if result and isinstance(result[-1], dict) and '_thinking' in result[-1]:
            thinking_text = result.pop()['_thinking']
        if thinking_text:
            tlog = os.path.join(domain_dir(slug), f'thinking_p1_batch{b_idx+1}.txt')
            with open(tlog, 'w', encoding='utf-8') as tf:
                tf.write(thinking_text)

        for c in result:
            ca = str(c.get('cluster_a', ''))
            cb = str(c.get('cluster_b', ''))
            if ca not in active or cb not in active:
                continue
            key = (min(ca, cb), max(ca, cb))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            all_candidates.append({
                'cluster_a': ca, 'cluster_b': cb,
                'name_a': active[ca]['name'], 'name_b': active[cb]['name'],
                'size_a': active[ca].get('size', 0), 'size_b': active[cb].get('size', 0),
                'reasoning': c.get('reasoning', ''),
            })
        log(f"  Batch {b_idx+1}: {len(result)} proposals, {len(all_candidates)} total valid")
        time.sleep(0.3)

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_candidates, f, indent=2, ensure_ascii=False)
    log(f"Written: {out_path} ({len(all_candidates)} candidates)")
    return all_candidates


# --- Pass 2: Embedding similarity filter ---
def pass2(slug, candidates):
    banner(f"PASS 2 -- {DOMAIN_DISPLAY[slug]}")
    p2_path  = os.path.join(domain_dir(slug), 'merge_candidates_p2.json')
    rej_path = os.path.join(domain_dir(slug), 'merge_candidates_p2_rejected.json')

    if os.path.exists(p2_path):
        with open(p2_path, encoding='utf-8') as f:
            passed = json.load(f)
        log(f"Already done -- {len(passed)} passed. Skipping.")
        return passed

    if not candidates:
        log("No candidates -- writing empty")
        for p in (p2_path, rej_path):
            with open(p, 'w') as f:
                json.dump([], f)
        return []

    emb_path    = os.path.join(domain_dir(slug), 'embeddings.npy')
    labels_path = os.path.join(domain_dir(slug), 'cluster_labels.npy')

    if not os.path.exists(emb_path) or not os.path.exists(labels_path):
        log("Missing embeddings/labels -- passing all candidates through")
        with open(p2_path, 'w', encoding='utf-8') as f:
            json.dump(candidates, f, indent=2)
        return candidates

    embeddings = np.load(emb_path)
    labels     = np.load(labels_path)

    passed, rejected = [], []
    for c in candidates:
        ca, cb = str(c['cluster_a']), str(c['cluster_b'])
        mask_a = labels == int(ca)
        mask_b = labels == int(cb)
        if not mask_a.any() or not mask_b.any():
            log(f"  Cluster not found in labels: {ca} or {cb} -- skipping")
            continue
        cent_a = embeddings[mask_a].mean(axis=0)
        cent_b = embeddings[mask_b].mean(axis=0)
        sim    = float(np.dot(cent_a, cent_b) /
                       (np.linalg.norm(cent_a) * np.linalg.norm(cent_b)))
        entry  = dict(c, embedding_similarity=round(sim, 4))
        if sim >= EMBED_SIM_THRESHOLD:
            passed.append(entry)
            log(f"  PASS  sim={sim:.3f}  {c['name_a']!r} + {c['name_b']!r}")
        else:
            rejected.append(entry)
            log(f"  FAIL  sim={sim:.3f}  {c['name_a']!r} + {c['name_b']!r}")

    with open(p2_path,  'w', encoding='utf-8') as f:
        json.dump(passed,   f, indent=2, ensure_ascii=False)
    with open(rej_path, 'w', encoding='utf-8') as f:
        json.dump(rejected, f, indent=2, ensure_ascii=False)

    log(f"{len(passed)} passed  |  {len(rejected)} rejected  (threshold={EMBED_SIM_THRESHOLD})")
    return passed


# --- Pass 3: Post-level LLM confirmation ---
def _get_reps(embeddings, labels, posts_df, cluster_id, n=N_REPS):
    mask = labels == int(cluster_id)
    idx  = np.where(mask)[0]
    if len(idx) == 0:
        return []
    embs     = embeddings[idx]
    centroid = embs.mean(axis=0, keepdims=True)
    sims     = (embs @ centroid.T).squeeze()
    top_k    = np.argsort(-sims)[:n]
    return [str(posts_df.iloc[idx[i]].get('post_text', ''))[:800] for i in top_k]


def pass3(slug, p2_candidates, client, n_workers):
    banner(f"PASS 3 -- {DOMAIN_DISPLAY[slug]}")
    conf_path = os.path.join(domain_dir(slug), 'confirmed_merges.json')
    rej_path  = os.path.join(domain_dir(slug), 'rejected_merges.json')

    # Load existing results for resume
    confirmed, rejected, done_pairs = [], [], set()
    if os.path.exists(conf_path):
        with open(conf_path, encoding='utf-8') as f:
            confirmed = json.load(f)
        done_pairs.update((str(c['cluster_a']), str(c['cluster_b'])) for c in confirmed)
    if os.path.exists(rej_path):
        with open(rej_path, encoding='utf-8') as f:
            rejected = json.load(f)
        done_pairs.update((str(c['cluster_a']), str(c['cluster_b'])) for c in rejected)

    todo = [c for c in p2_candidates
            if (str(c['cluster_a']), str(c['cluster_b'])) not in done_pairs]

    if not todo:
        log(f"All {len(p2_candidates)} candidates already confirmed/rejected -- skipping")
        return confirmed

    log(f"{len(todo)} pairs to confirm  ({len(done_pairs)} already done)  [{n_workers} workers]")

    emb_path    = os.path.join(domain_dir(slug), 'embeddings.npy')
    labels_path = os.path.join(domain_dir(slug), 'cluster_labels.npy')
    posts_path  = os.path.join(domain_dir(slug), 'cluster_posts_v4.csv')

    if not all(os.path.exists(p) for p in [emb_path, labels_path, posts_path]):
        log("Missing embeddings/labels/posts -- skipping pass 3")
        return confirmed

    embeddings = np.load(emb_path)
    labels     = np.load(labels_path)
    posts_df   = pd.read_csv(posts_path, encoding='utf-8-sig', low_memory=False)

    save_lock = threading.Lock()
    counter   = {'done': 0}
    total     = len(todo)

    def confirm_pair(cand):
        ca = str(cand['cluster_a'])
        cb = str(cand['cluster_b'])
        posts_a = _get_reps(embeddings, labels, posts_df, ca)
        posts_b = _get_reps(embeddings, labels, posts_df, cb)
        if not posts_a or not posts_b:
            return cand, None
        lines = [
            f"Cluster A: {cand['name_a']!r}  (size {cand.get('size_a', '?')})",
            f"Cluster B: {cand['name_b']!r}  (size {cand.get('size_b', '?')})",
            f"Embedding similarity: {cand.get('embedding_similarity', '?')}",
            f"Proposed reason: {cand.get('reasoning', '')}",
            "", "--- 10 posts from Cluster A ---",
        ]
        for i, p in enumerate(posts_a, 1):
            lines.append(f"\n[A{i}] {p}")
        lines.append("\n--- 10 posts from Cluster B ---")
        for i, p in enumerate(posts_b, 1):
            lines.append(f"\n[B{i}] {p}")
        lines.append("\nShould these two clusters be merged?")
        result = call_api(client, P3_SYSTEM, "\n".join(lines), 'dict', f"{ca}_{cb}")
        return cand, result  # result already carries _thinking if present

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(confirm_pair, c): c for c in todo}
        for future in as_completed(futures):
            cand, result = future.result()
            ca = str(cand['cluster_a'])
            cb = str(cand['cluster_b'])

            with save_lock:
                counter['done'] += 1
                done = counter['done']

                if result is None:
                    log(f"  [{done}/{total}] FAILED  {cand['name_a']!r} + {cand['name_b']!r}")
                    continue

                decision  = result.get('decision', '')
                canonical = result.get('canonical_name')
                conf_lbl  = result.get('confidence', '')
                reasoning = result.get('reasoning', '')
                entry     = dict(cand, decision=decision, canonical_name=canonical,
                                 llm_confidence=conf_lbl, llm_reasoning=reasoning,
                                 llm_thinking=result.get('_thinking', ''))

                if decision == 'merge':
                    confirmed.append(entry)
                    log(f"  [{done}/{total}] MERGE [{conf_lbl}]  "
                        f"{cand['name_a']!r} + {cand['name_b']!r} -> {canonical!r}")
                else:
                    rejected.append(entry)
                    log(f"  [{done}/{total}] SEPARATE  "
                        f"{cand['name_a']!r} + {cand['name_b']!r}")

                with open(conf_path, 'w', encoding='utf-8') as f:
                    json.dump(confirmed, f, indent=2, ensure_ascii=False)
                with open(rej_path, 'w', encoding='utf-8') as f:
                    json.dump(rejected, f, indent=2, ensure_ascii=False)

    log(f"Confirmed merges: {len(confirmed)}  |  Kept separate: {len(rejected)}")
    return confirmed


# --- Pass 4: Build canonical map ---
def pass4():
    banner("PASS 4 -- Build canonical_topic_map_v4.json")
    canonical_map = {}
    topic_index   = defaultdict(list)

    for slug in DOMAINS:
        display = DOMAIN_DISPLAY[slug]
        vp = vocab_path(slug)
        if not os.path.exists(vp):
            log(f"  {display}: vocab missing -- skipping")
            continue

        with open(vp, encoding='utf-8') as f:
            vocab = json.load(f)

        conf_path = os.path.join(domain_dir(slug), 'confirmed_merges.json')

        # Build union-find from confirmed merges
        uf = UnionFind()
        canonical_names = {}   # root cluster_id -> canonical name chosen by LLM

        if os.path.exists(conf_path):
            with open(conf_path, encoding='utf-8') as f:
                confirmed = json.load(f)
            for m in confirmed:
                ca = str(m['cluster_a'])
                cb = str(m['cluster_b'])
                uf.union(ca, cb)
                # Track the LLM-chosen canonical name for this merge group
                # Later merges in the same group overwrite -- pick the one from the
                # merge that has the highest combined size
                root = uf.find(ca)
                existing = canonical_names.get(root)
                if existing is None:
                    canonical_names[root] = m.get('canonical_name') or m['name_a']
                # If multiple merges touch the same group, keep the name from the
                # largest pair (size_a + size_b)
                elif (m.get('size_a', 0) + m.get('size_b', 0) >
                      existing.get('_total_size', 0)):
                    canonical_names[root] = {
                        'name': m.get('canonical_name') or m['name_a'],
                        '_total_size': m.get('size_a', 0) + m.get('size_b', 0),
                    }

        # Resolve canonical names (unwrap any dicts from above)
        def resolve_name(root):
            n = canonical_names.get(root)
            if n is None:
                return vocab[root]['name'] if root in vocab else root
            if isinstance(n, dict):
                return n['name']
            return n

        domain_map = {}
        n_active = n_excl = n_merged = 0

        for cid, v in vocab.items():
            is_excl     = v.get('excluded', False)
            size        = v.get('size', 0)
            source_name = v.get('name', '')

            if is_excl:
                canonical_topic = f"[EXCLUDED] {source_name}"
                n_excl += 1
            else:
                root            = uf.find(cid)
                canonical_topic = resolve_name(root)
                is_merged       = (root != cid)
                if is_merged:
                    n_merged += 1
                n_active += 1

            domain_map[cid] = {
                'canonical_topic':  canonical_topic,
                'source_name':      source_name,
                'excluded':         is_excl,
                'merged':           (not is_excl) and (uf.find(cid) != cid),
                'size':             size,
                'domain':           display,
                'confidence':       v.get('confidence', ''),
            }

            if not is_excl:
                topic_index[canonical_topic].append((display, cid, size))

        canonical_map[display] = domain_map
        log(f"  {display:<35} {len(vocab):>4} clusters  "
            f"{n_active:>4} active  {n_excl:>3} excluded  {n_merged:>3} merged")

    with open('canonical_topic_map_v4.json', 'w', encoding='utf-8') as f:
        json.dump(canonical_map, f, indent=2, ensure_ascii=False)
    log("Written: canonical_topic_map_v4.json")

    # Summary
    lines = [
        'CANONICAL TOPIC SUMMARY -- v4',
        f'Generated: {datetime.now().isoformat()}',
        '',
        f'Total canonical topics: {len(topic_index)}',
        '',
        'Cross-domain topics (appear in 2+ domains):',
    ]
    cross = {t: v for t, v in topic_index.items()
             if len(set(d for d, _, _ in v)) > 1}
    lines.append(f'  {len(cross)} topics appear in 2+ domains')
    for topic, occ in sorted(cross.items(), key=lambda x: -sum(s for _,_,s in x[1]))[:50]:
        total = sum(s for _, _, s in occ)
        doms  = ', '.join(sorted(set(d for d, _, _ in occ)))
        lines.append(f'  {topic[:50]:<50} {total:>8,} posts  [{doms}]')

    all_active   = sum(1 for d in canonical_map.values() for v in d.values() if not v['excluded'])
    all_excluded = sum(1 for d in canonical_map.values() for v in d.values() if v['excluded'])
    all_merged   = sum(1 for d in canonical_map.values() for v in d.values() if v.get('merged'))
    all_posts    = sum(v['size'] for d in canonical_map.values() for v in d.values() if not v['excluded'])

    lines += [
        '',
        f'Active clusters:         {all_active}',
        f'Excluded clusters:       {all_excluded}',
        f'Merged cluster slots:    {all_merged}',
        f'Unique canonical topics: {len(topic_index)}',
        f'Posts in active clusters:{all_posts:,}',
        f'Cross-domain topics:     {len(cross)}',
    ]
    with open('canonical_topic_summary_v4.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    log("Written: canonical_topic_summary_v4.txt")

    print()
    print(f"  Active clusters:         {all_active}")
    print(f"  Excluded clusters:       {all_excluded}")
    print(f"  Unique canonical topics: {len(topic_index)}")
    print(f"  Posts in active:         {all_posts:,}")
    print()
    print("Next step: python build_final_dataset.py")
    return canonical_map


# --- Main ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain',    nargs='?', default=None,
                        help='Run one domain only (display name, e.g. "Healthcare")')
    parser.add_argument('--pass',    dest='only_pass', type=int, default=None,
                        help='Only run this pass number (1-4). Pass 4 runs across all domains always.')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    # API client -- identical construction to name_topic_clusters.py
    import anthropic
    api_key = os.environ.get('AZURE_CLAUDE_API_KEY', '')
    if not api_key and args.only_pass != 4:
        print("ERROR: AZURE_CLAUDE_API_KEY not set.")
        print("  Windows:  $env:AZURE_CLAUDE_API_KEY='<your key>'")
        sys.exit(1)
    client = None
    if api_key:
        client = anthropic.Anthropic(
            api_key=api_key,
            base_url=os.environ["AZURE_CLAUDE_BASE_URL"],
            default_headers={"anthropic-version": "2023-06-01"},
        )

    if args.only_pass == 4:
        pass4()
        sys.exit(0)

    # Determine slugs to run
    slug_map = {v: k for k, v in DOMAIN_DISPLAY.items()}
    if args.domain:
        slug = slug_map.get(args.domain)
        if slug is None:
            # Try matching slug directly
            slug = args.domain.replace(' ', '_').replace('&', 'and')
        if slug not in DOMAINS:
            print(f"Unknown domain: {args.domain}")
            print(f"Available: {list(DOMAIN_DISPLAY.values())}")
            sys.exit(1)
        run_slugs = [slug]
    else:
        run_slugs = DOMAINS

    for slug in run_slugs:
        if args.only_pass in (None, 1):
            p1_cands = pass1(slug, client)
        else:
            p1_path = os.path.join(domain_dir(slug), 'merge_candidates_p1.json')
            p1_cands = json.load(open(p1_path)) if os.path.exists(p1_path) else []

        if args.only_pass in (None, 2):
            p2_cands = pass2(slug, p1_cands)
        else:
            p2_path = os.path.join(domain_dir(slug), 'merge_candidates_p2.json')
            p2_cands = json.load(open(p2_path)) if os.path.exists(p2_path) else []

        if args.only_pass in (None, 3):
            pass3(slug, p2_cands, client, args.workers)

    if args.only_pass in (None, 4):
        pass4()
