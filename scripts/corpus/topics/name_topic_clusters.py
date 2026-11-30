"""
name_topic_clusters.py
----------------------
Names the topic clusters produced by build_topic_clusters.py with an LLM.

  - Reads cluster_labels.npy and cluster_posts_v4.csv for each domain under
    bertopic_v4/, which is expected beside this script
  - Concurrent workers, save-after-every-result, full text no truncation,
    centroid computation, resume safety

Usage:
  python name_topic_clusters.py                                   # all 7 domains
  python name_topic_clusters.py "Technology & Engineering"        # one domain
  python name_topic_clusters.py --test_mode                       # 3 clusters only
  python name_topic_clusters.py --workers 8                       # custom concurrency

Requires:
  pip install anthropic numpy pandas
  export AZURE_CLAUDE_API_KEY=...
  export AZURE_CLAUDE_BASE_URL=...
"""

import argparse, json, os, sys, io, time, logging
import numpy as np
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# --- Config ---
BERTOPIC_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bertopic_v4')
MODEL             = 'claude-sonnet-5-5'
N_REPRESENTATIVES = 10
DEFAULT_WORKERS   = 16

ALL_DOMAINS = [
    'Business & Entrepreneurship',
    'Education & EdTech',
    'Finance & Investing',
    'Healthcare',
    'Marketing & Growth',
    'Professional Services',
    'Technology & Engineering',
]

# --- Prompt ---
SYSTEM_PROMPT = """You are naming clusters of social media posts for a cross-platform
behavioural research study. Each cluster was formed by an independent embedding-based
similarity method. Your job is to give each cluster a clean, accurate name.

## Rules

- 2-5 words, lowercase, no punctuation except spaces
- Abstract away from specific tool, product, or company names to the underlying subject,
  UNLESS the cluster is genuinely and entirely about one specific named thing (e.g. a
  whole cluster about one specific framework or open-source project) -- in that case
  naming it directly is correct
- The name must describe what unites ALL posts shown, not just the longest or most
  prominent one. Read all posts before deciding. Weight them equally.
- Do not describe individual posts or list multiple topics -- find the single concept
  that connects them all
- Write the name the way someone would search for these posts: what would someone
  type to find content like this?
- Do not use platform names (LinkedIn, Reddit, Quora, Twitter) in the name

## Specificity

Names should sit at the mid level of specificity:
- Too broad: "software tools" / "healthcare" / "business strategy"
- Too narrow: "PagerDuty incident routing for on-call teams"
- Right level: "incident management tooling" / "GLP-1 prescribing trends"

Exception: if a cluster is genuinely and entirely about one specific named thing,
name it directly. "ruby on rails ecosystem" is correct if all posts are about Rails.

## Noise clusters

Some clusters may contain corpus noise -- job board bot posts, near-identical
duplicates, or platform meta-commentary. Name these honestly:
  - Near-identical job board postings -> "job board postings"
  - Posts about how to use a social platform -> "social platform usage strategy"
  - Spam or promotional content -> "promotional content"
Use low confidence for these.

## Return format

Return ONLY a JSON object, no preamble, no markdown fences:
{
  "name": "<2-5 word lowercase name>",
  "confidence": "<high|medium|low>",
  "reasoning": "<one sentence: what connects all these posts>"
}

confidence guide:
  high   -- clear single concept uniting all posts
  medium -- mostly one concept with some noise posts
  low    -- posts seem to be about different things, OR this is a noise cluster"""

# --- Helpers ---
def domain_slug(domain):
    return domain.replace(' ', '_').replace('&', 'and')

def domain_dir(domain):
    return os.path.join(BERTOPIC_DIR, domain_slug(domain))

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def banner(title):
    print(f"\n{'='*60}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'='*60}", flush=True)

def get_file_paths(domain):
    ddir        = domain_dir(domain)
    emb_path    = os.path.join(ddir, 'embeddings.npy')
    labels_path = os.path.join(ddir, 'cluster_labels.npy')
    posts_path  = os.path.join(ddir, 'cluster_posts_v4.csv')
    return emb_path, labels_path, posts_path

def build_representatives(embeddings, labels, posts_df):
    representatives = {}
    unique_labels   = sorted(set(labels[labels != -1]))
    for label in unique_labels:
        mask         = labels == label
        idx          = np.where(mask)[0]
        cluster_embs = embeddings[idx]
        centroid     = cluster_embs.mean(axis=0, keepdims=True)
        sims         = (cluster_embs @ centroid.T).squeeze()
        top_k        = np.argsort(-sims)[:N_REPRESENTATIVES]
        top_idx      = idx[top_k]
        reps = [{'text': str(posts_df.iloc[gi].get('post_text', ''))}
                for gi in top_idx]
        representatives[str(label)] = {'size': int(mask.sum()),
                                       'representative_posts': reps}
    return representatives

def clean_text(text):
    """Strip unicode decorative characters (bold/italic mathematical alphanum) that cause API issues."""
    import unicodedata
    # Normalize to NFKC -- converts mathematical bold/italic chars to ASCII equivalents
    return unicodedata.normalize('NFKC', str(text))

def build_user_message(cluster_id, cluster_info):
    lines = [
        f"Cluster: {cluster_id}",
        f"Cluster size: {cluster_info['size']} posts",
        f"Showing {len(cluster_info['representative_posts'])} posts "
        f"closest to the cluster centroid. Read all of them before naming.\n",
    ]
    for i, post in enumerate(cluster_info['representative_posts'], 1):
        lines.append(f"--- Post {i} ---")
        lines.append(clean_text(post['text']))
        lines.append("")
    return "\n".join(lines)

def call_api(client, user_message, cluster_id, logger):
    last_error = 'unknown'
    for attempt in range(3):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=500,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            text_blocks = [b for b in response.content if hasattr(b, 'text')]
            if not text_blocks:
                raise ValueError(f"No text block in response -- got: {[type(b).__name__ for b in response.content]}")
            raw = text_blocks[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            return json.loads(raw)
        except json.JSONDecodeError as e:
            last_error = f"JSON_DECODE: {e} | raw={raw[:200]!r}"
            logger.warning(f"JSON_ERROR cluster={cluster_id} attempt={attempt+1} err={e} raw={raw[:200]!r}")
            time.sleep(2 ** (attempt + 1))
        except Exception as e:
            err_str = str(e)
            last_error = f"{type(e).__name__}: {err_str}"
            logger.warning(f"API_ERROR cluster={cluster_id} attempt={attempt+1} "
                           f"type={type(e).__name__} err={err_str}")
            if 'rate' in err_str.lower() or '429' in err_str:
                time.sleep(10 * (attempt + 1))
            else:
                time.sleep(2 ** (attempt + 1))
    logger.error(f"CLUSTER_FAILED cluster={cluster_id} last_error={last_error}")
    return last_error  # return error string instead of None so caller can log it

# --- Per-domain run ---
def run_domain(domain, client, n_workers, test_mode=False, test_n=3):
    banner(f"DOMAIN: {domain}")
    ddir = domain_dir(domain)
    emb_path, labels_path, posts_path = get_file_paths(domain)

    for p in [emb_path, labels_path, posts_path]:
        if not os.path.exists(p):
            log(f"Missing: {p} -- skipping")
            return None

    vocab_path = os.path.join(ddir, f"canonical_vocabulary_{domain_slug(domain)}.json")
    log_path   = os.path.join(ddir, 'naming_log.txt')

    # Resume: load already-named clusters
    existing = {}
    if os.path.exists(vocab_path):
        with open(vocab_path, encoding='utf-8') as f:
            existing = json.load(f)
        log(f"Resuming -- {len(existing)} clusters already named")

    logger = logging.getLogger(f"naming_{domain_slug(domain)}")
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        fh = logging.FileHandler(log_path, encoding='utf-8', mode='a')
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(fh)

    log("Loading embeddings and cluster labels ...")
    embeddings = np.load(emb_path)
    labels     = np.load(labels_path)
    posts_df   = pd.read_csv(posts_path, encoding='utf-8-sig', low_memory=False)

    if embeddings.shape[0] != len(labels):
        log(f"Shape mismatch: emb={embeddings.shape[0]} labels={len(labels)} -- skipping")
        return None

    log("Building representative posts ...")
    representatives = build_representatives(embeddings, labels, posts_df)
    n_clusters      = len(representatives)
    log(f"{n_clusters} clusters to name")

    to_name = {k: v for k, v in representatives.items() if k not in existing}
    if test_mode:
        to_name = dict(list(to_name.items())[:test_n])
        log(f"TEST MODE -- naming {len(to_name)} clusters")
    else:
        log(f"{len(to_name)} to name  ({len(existing)} already done)  "
            f"[{n_workers} workers]")

    results   = dict(existing)
    low_conf  = []
    failed    = []
    save_lock = threading.Lock()
    counter   = {'done': 0}
    total     = len(to_name)

    def name_cluster(args):
        cluster_id, cluster_info = args
        user_msg = build_user_message(cluster_id, cluster_info)
        return cluster_id, cluster_info, call_api(client, user_msg, cluster_id, logger)

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(name_cluster, (cid, info)): cid
            for cid, info in to_name.items()
        }
        for future in as_completed(futures):
            cluster_id, cluster_info, result = future.result()

            with save_lock:
                counter['done'] += 1
                done = counter['done']

                if result is None or isinstance(result, str):
                    failed.append(cluster_id)
                    reason = result if isinstance(result, str) else 'unknown'
                    log(f"  [{done}/{total}] cluster {cluster_id} "
                        f"({cluster_info['size']} posts): FAILED -- {reason}")
                    continue

                name       = result.get('name', '')
                confidence = result.get('confidence', '')
                reasoning  = result.get('reasoning', '')

                results[cluster_id] = {
                    'name':       name,
                    'confidence': confidence,
                    'reasoning':  reasoning,
                    'size':       cluster_info['size'],
                }

                if confidence == 'low':
                    low_conf.append(cluster_id)

                log(f"  [{done}/{total}] cluster {cluster_id} "
                    f"({cluster_info['size']} posts) -> {name!r} [{confidence}]")
                logger.info(f"NAMED cluster={cluster_id} size={cluster_info['size']} "
                            f"name={name!r} confidence={confidence}")

                # Save after every result -- fully resume-safe
                with open(vocab_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)

    log(f"Written: {vocab_path} ({len(results)} clusters named)")

    if low_conf:
        log(f"  LOW CONFIDENCE ({len(low_conf)}) -- worth human review:")
        for cid in low_conf:
            log(f"    cluster {cid}: {results[cid]['name']!r} -- "
                f"{results[cid]['reasoning']}")
    if failed:
        log(f"  FAILED ({len(failed)}) -- rerun to retry: {failed}")

    return {
        'domain':     domain,
        'n_clusters': n_clusters,
        'named':      len(results),
        'low_conf':   len(low_conf),
        'failed':     len(failed),
    }

# --- Main ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('domain', nargs='?', default=None)
    parser.add_argument('--test_mode', action='store_true')
    parser.add_argument('--test_n', type=int, default=3)
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    import anthropic
    api_key = os.environ.get('AZURE_CLAUDE_API_KEY', '')
    if not api_key:
        print("ERROR: AZURE_CLAUDE_API_KEY not set.")
        print("  Windows:  $env:AZURE_CLAUDE_API_KEY='<your key>'")
        print("  Linux:    export AZURE_CLAUDE_API_KEY='<your key>'")
        sys.exit(1)
    client = anthropic.Anthropic(
        api_key=api_key,
        base_url=os.environ["AZURE_CLAUDE_BASE_URL"],
        default_headers={"anthropic-version": "2023-06-01"},
    )

    log(f"Workers: {args.workers}  |  Model: {MODEL}")
    domains     = [args.domain] if args.domain else ALL_DOMAINS
    all_results = []

    for domain in domains:
        result = run_domain(domain, client,
                            n_workers=args.workers,
                            test_mode=args.test_mode,
                            test_n=args.test_n)
        if result:
            all_results.append(result)

    if len(all_results) > 1:
        banner("BATCH SUMMARY")
        log(f"{'Domain':<35} {'Clusters':>9} {'Named':>7} "
            f"{'LowConf':>8} {'Failed':>7}")
        log("-" * 70)
        for r in all_results:
            log(f"{r['domain']:<35} {r['n_clusters']:>9} {r['named']:>7} "
                f"{r['low_conf']:>8} {r['failed']:>7}")

    log("Done.")
