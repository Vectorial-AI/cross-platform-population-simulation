"""
build_pos_layer.py: the syntactic layer of the stylometric suite.

Runs spaCy (en_core_web_sm: tagger + dependency parser, no NER, no lemmatiser) over every unique post text
and writes integer counts per text to stylo_pos_unique.parquet, keyed by the same text_id that
stylo_unique.parquet uses. build_stylometry.py joins the two by text_id and pools the counts into
group rates exactly like the other families (sum of counts / sum of tokens), so nothing here is averaged
per post.

Why this layer exists (verified sources in the literature review):
  POS-bearing features are the LEAST topic-susceptible stylometric class (Mikros and Argiri 2007;
  Altakrori et al. 2021 Findings EMNLP); vocabulary richness, word length and character frequencies
  are the MOST. The lexical suite is built from the second class; this adds the first.

WHAT IS COUNTED PER TEXT (all integers; rates are formed later)
  tokens              alphabetic or numeric tokens (punctuation and whitespace excluded)
  sents_parsed        sentences according to the parser
  upos_*              17 Universal POS tags                            [POS unigram distribution]
  tag_*               33 Penn Treebank tags                            [fine-grained POS, Writeprints / JStylo]
  bg_X_Y              UPOS bigrams, 17 x 17 = 289                      [POS n-grams, Weerasinghe et al. 2021]
  grammatical (after Biber 1988 as operationalised by BiberPlus / Alkiek et al. 2025, and Reinhart et al. 2025):
    articles, nominalisations (noun with -tion/-sion/-ment/-ness/-ity), passives, agentless passives,
    by-passives, past tense, perfect aspect, progressive aspect, participial clauses (-ing / -ed clauses),
    that complement clauses, that-deletion (complement clause with no 'that'), WH relative clauses,
    to-infinitive clauses, subordinate clauses (all), attributive adjectives, predicative adjectives,
    clausal coordination, phrasal coordination, stranded prepositions, split infinitives, imperatives,
    interjections, content words (lexical density numerator), proper nouns are in upos_PROPN
  pronoun persons     I, we, you, he, she, they, it (direct audience-design features)
  dependency          sum of |head - dependent| distances and the number of arcs (mean dependency
                      distance = ratio), summed maximum tree depth over sentences (mean depth = ratio)
  The Heylighen-Dewaele F-score and lexical density are formed downstream from these counts.

RUNTIME
  Resumable: texts are processed in shards of --shard texts, each written to pos_shards/pos_NNNN.parquet;
  a rerun skips finished shards. --bench N times N texts on one worker and prints the full-run estimate.
  Texts are cleaned exactly as in build_stylometry.py (URLs, @-mentions and #hashtags removed; those are
  already counted in the habit family). No truncation.

USAGE
  pip install -U spacy                      (once)
  python -m spacy download en_core_web_sm   (once)
  python build_pos_layer.py --bench 20000
  python build_pos_layer.py              (full run; rerun to resume)
  python build_pos_layer.py --limit 50000   (random sample from the cached columns, for testing)
"""

import argparse, glob, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import numpy as np
import pandas as pd

CACHE_PQ = "stylo_cache_cols.parquet"
SHARD_DIR = "pos_shards"
OUT = "stylo_pos_unique.parquet"
META_OUT = "stylo_pos_meta.json"
MODEL = "en_core_web_sm"
CHUNK = 2_000                                   # texts per worker task

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")
WS_RE = re.compile(r"[ \t]+")

UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
PTB = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "MD", "NN", "NNS", "NNP", "NNPS", "JJ", "JJR", "JJS", "RB", "RBR", "RBS",
       "PRP", "PRP$", "DT", "PDT", "IN", "CC", "WDT", "WP", "WP$", "WRB", "EX", "UH", "CD", "TO", "RP", "FW"]
GRAM = ["articles", "nominalizations_tag", "passives", "agentless_passives", "by_passives", "past_tense", "perfect_aspect",
        "progressive_aspect", "participial_clauses", "that_clauses", "that_deletion", "wh_relatives", "to_clauses",
        "subordinate_clauses", "attributive_adj", "predicative_adj", "clausal_coord", "phrasal_coord", "stranded_prep",
        "split_infinitives", "imperatives", "interjections", "content_words",
        "pron_i", "pron_we", "pron_you", "pron_he", "pron_she", "pron_they", "pron_it",
        "dep_distance_sum", "dep_arcs", "tree_depth_sum"]
COLS = ["tokens", "sents_parsed"] + [f"upos_{u}" for u in UPOS] + [f"tag_{t.replace('$', 'S')}" for t in PTB] \
       + [f"bg_{a}_{b}" for a in UPOS for b in UPOS] + GRAM
IX = {c: i for i, c in enumerate(COLS)}

PRON = {"pron_i": ["i", "me", "my", "mine", "myself"], "pron_we": ["we", "us", "our", "ours", "ourselves"],
        "pron_you": ["you", "your", "yours", "yourself", "yourselves", "u", "ur"],
        "pron_he": ["he", "him", "his", "himself"], "pron_she": ["she", "her", "hers", "herself"],
        "pron_they": ["they", "them", "their", "theirs", "themselves"], "pron_it": ["it", "its", "itself"]}
HAVE = ["have", "has", "had", "having", "'ve", "'d", "ve"]
BE = ["am", "is", "are", "was", "were", "be", "been", "being", "'m", "'s", "'re", "m", "re"]
ARTICLES = ["the", "a", "an"]
NOMZ_RE = re.compile(r"\w{3,}(tion|tions|sion|sions|ment|ments|ness|nesses|ity|ities)$")

_NLP = None
_H = None


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(t):
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = HASHTAG_RE.sub(" ", t)
    t = t.replace("’", "'").replace("‘", "'")
    return WS_RE.sub(" ", t).strip()


def _init():
    """Load spaCy once per worker and precompute the string hashes the vectorised feature code needs."""
    global _NLP, _H
    import spacy
    _NLP = spacy.load(MODEL, exclude=["ner", "lemmatizer"])
    _NLP.max_length = 5_000_000
    S = _NLP.vocab.strings
    h = {}
    h["pos"] = {u: S.add(u) for u in UPOS}
    h["tag"] = {t: S.add(t) for t in PTB}
    for d in ["ROOT", "aux", "auxpass", "nsubj", "nsubjpass", "agent", "mark", "ccomp", "xcomp", "advcl", "acl", "relcl",
              "amod", "acomp", "pobj", "prep", "prt", "conj", "dep"]:
        h[d] = S.add(d)
    h["pron"] = {k: np.array([S.add(w) for w in v], dtype=np.uint64) for k, v in PRON.items()}
    h["have"] = np.array([S.add(w) for w in HAVE], dtype=np.uint64)
    h["be"] = np.array([S.add(w) for w in BE], dtype=np.uint64)
    h["art"] = np.array([S.add(w) for w in ARTICLES], dtype=np.uint64)
    h["that"] = S.add("that")
    h["by"] = S.add("by")
    _H = h


def features(doc, out):
    """Fill one row of counts from a parsed doc. Vectorised over doc.to_array; one Python loop only over nouns."""
    from spacy.attrs import POS, TAG, DEP, HEAD, LOWER, IS_ALPHA, IS_DIGIT, SENT_START, ORTH
    H = _H
    n = len(doc)
    if n == 0:
        return
    A = doc.to_array([POS, TAG, DEP, HEAD, LOWER, IS_ALPHA, IS_DIGIT, SENT_START])
    pos, tag, dep, head, low, alpha, digit, sstart = (A[:, i] for i in range(8))
    head = head.astype(np.int64)                              # HEAD is a signed relative offset stored in uint64
    idx = np.arange(n)
    headi = idx + head                                        # absolute head index
    is_tok = (alpha == 1) | (digit == 1)
    out[IX["tokens"]] = int(is_tok.sum())
    sent_id = np.cumsum(sstart == 1) - 1
    sent_id[sent_id < 0] = 0
    n_sent = int(sent_id.max()) + 1 if n else 0
    out[IX["sents_parsed"]] = n_sent

    pos_h, tag_h = H["pos"], H["tag"]
    # UPOS unigrams and bigrams
    pos_code = np.full(n, -1, dtype=np.int64)
    for k, u in enumerate(UPOS):
        pos_code[pos == pos_h[u]] = k
    valid = pos_code >= 0
    cnt = np.bincount(pos_code[valid], minlength=len(UPOS))
    base = IX["upos_ADJ"]
    out[base:base + len(UPOS)] = cnt.astype(np.uint32)
    if n > 1:
        a, b = pos_code[:-1], pos_code[1:]
        ok = (a >= 0) & (b >= 0) & (sent_id[:-1] == sent_id[1:])
        bg = np.bincount(a[ok] * len(UPOS) + b[ok], minlength=len(UPOS) ** 2)
        base = IX["bg_ADJ_ADJ"]
        out[base:base + len(UPOS) ** 2] = bg.astype(np.uint32)
    # Penn tags
    for t in PTB:
        out[IX[f"tag_{t.replace('$', 'S')}"]] = int((tag == tag_h[t]).sum())

    def pos_is(*names):
        m = np.zeros(n, dtype=bool)
        for nm in names:
            m |= pos == pos_h[nm]
        return m

    def tag_is(*names):
        m = np.zeros(n, dtype=bool)
        for nm in names:
            m |= tag == tag_h[nm]
        return m

    def dep_is(*names):
        m = np.zeros(n, dtype=bool)
        for nm in names:
            m |= dep == H[nm]
        return m

    head_pos = pos[headi]
    head_tag = tag[headi]
    head_dep = dep[headi]

    def heads_of(mask):                      # set of head indices of tokens in mask
        return np.unique(headi[mask])

    g = {}
    g["articles"] = int((np.isin(low, H["art"]) & pos_is("DET")).sum())
    g["passives"] = int(dep_is("auxpass").sum())
    agent_heads = heads_of(dep_is("agent"))
    nsp = dep_is("nsubjpass")
    g["agentless_passives"] = int((nsp & ~np.isin(headi, agent_heads)).sum())
    g["by_passives"] = int((nsp & np.isin(headi, agent_heads)).sum())
    g["past_tense"] = int(tag_is("VBD").sum())
    g["perfect_aspect"] = int((dep_is("aux") & np.isin(low, H["have"]) & (head_tag == tag_h["VBN"])).sum())
    g["progressive_aspect"] = int((dep_is("aux") & np.isin(low, H["be"]) & (head_tag == tag_h["VBG"])).sum())
    g["participial_clauses"] = int((tag_is("VBG", "VBN") & dep_is("advcl", "acl")).sum())
    that_mark = dep_is("mark") & (low == H["that"])
    g["that_clauses"] = int((that_mark & (head_dep == H["ccomp"])).sum())
    ccomp = dep_is("ccomp") & pos_is("VERB", "AUX")
    that_heads = heads_of(that_mark)
    g["that_deletion"] = int((ccomp & ~np.isin(idx, that_heads) & (head_pos == pos_h["VERB"])).sum())
    g["wh_relatives"] = int((tag_is("WDT", "WP", "WP$", "WRB") & (head_dep == H["relcl"])).sum())
    g["to_clauses"] = int((tag_is("TO") & dep_is("aux") & np.isin(head_dep, [H["xcomp"], H["advcl"], H["acl"], H["ccomp"], H["relcl"]])).sum())
    g["subordinate_clauses"] = int((dep_is("advcl", "ccomp", "xcomp", "acl", "relcl") & pos_is("VERB", "AUX")).sum())
    g["attributive_adj"] = int((pos_is("ADJ") & dep_is("amod")).sum())
    g["predicative_adj"] = int((pos_is("ADJ") & dep_is("acomp")).sum())
    cc = tag_is("CC")
    g["clausal_coord"] = int((cc & np.isin(head_pos, [pos_h["VERB"], pos_h["AUX"]])).sum())
    g["phrasal_coord"] = int((cc & np.isin(head_pos, [pos_h["NOUN"], pos_h["PROPN"], pos_h["ADJ"], pos_h["ADV"], pos_h["PRON"], pos_h["NUM"]])).sum())
    pobj = dep_is("pobj")
    right_obj_heads = np.unique(headi[pobj & (headi < idx)])      # prepositions whose object follows them
    g["stranded_prep"] = int((pos_is("ADP") & dep_is("prep") & ~np.isin(idx, right_obj_heads)).sum())
    if n > 2:
        g["split_infinitives"] = int((tag_is("TO")[:-2] & pos_is("ADV")[1:-1] & pos_is("VERB")[2:]).sum())
    else:
        g["split_infinitives"] = 0
    nsubj_heads = heads_of(dep_is("nsubj", "nsubjpass"))
    g["imperatives"] = int((dep_is("ROOT") & tag_is("VB") & ~np.isin(idx, nsubj_heads)).sum())
    g["interjections"] = int(pos_is("INTJ").sum())
    g["content_words"] = int(pos_is("NOUN", "VERB", "ADJ", "ADV", "PROPN").sum())
    for k, hs in H["pron"].items():
        g[k] = int(np.isin(low, hs).sum())
    arcs = ~dep_is("ROOT") & ~pos_is("PUNCT") & is_tok
    g["dep_distance_sum"] = int(np.abs(head[arcs]).sum())
    g["dep_arcs"] = int(arcs.sum())
    # tree depth: iterate head pointers; root tokens point to themselves
    depth = np.zeros(n, dtype=np.int64)
    cur = idx.copy()
    for _ in range(64):
        nxt = headi[cur]
        moving = nxt != cur
        if not moving.any():
            break
        depth[moving] += 1
        cur = np.where(moving, nxt, cur)
    sent_max = np.zeros(n_sent, dtype=np.int64)
    np.maximum.at(sent_max, sent_id, depth)
    g["tree_depth_sum"] = int(sent_max.sum())
    # tag-based nominalisations: only nouns are turned back into strings
    nouns = np.flatnonzero(pos_is("NOUN"))
    if len(nouns):
        orth = doc.to_array(ORTH)[nouns]
        S = doc.vocab.strings
        g["nominalizations_tag"] = sum(1 for h in orth if NOMZ_RE.search(S[int(h)].lower()))
    else:
        g["nominalizations_tag"] = 0
    for k, v in g.items():
        out[IX[k]] = v


def work(texts):
    out = np.zeros((len(texts), len(COLS)), dtype=np.uint32)
    cleaned = [clean(t) if t else "" for t in texts]
    for i, doc in enumerate(_NLP.pipe(cleaned, batch_size=256)):
        features(doc, out[i])
    return out


def load_texts(limit):
    if not os.path.exists(CACHE_PQ):
        sys.exit(f"{CACHE_PQ} not found. Run build_stylometry.py once (without --reuse) so the cached columns exist.")
    df = pd.read_parquet(CACHE_PQ, columns=["text_id", "post_text"])
    df = df.drop_duplicates("text_id").reset_index(drop=True)
    df = df.sort_values("text_id", kind="stable").reset_index(drop=True)   # deterministic shard contents
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=0).reset_index(drop=True)
    return df


def run_shards(df, workers, shard, t0):
    os.makedirs(SHARD_DIR, exist_ok=True)
    n_sh = (len(df) + shard - 1) // shard
    done_before = 0
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        t_start = time.time(); texts_done = 0
        for s in range(n_sh):
            path = os.path.join(SHARD_DIR, f"pos_{s:04d}.parquet")
            if os.path.exists(path):
                done_before += 1
                continue
            part = df.iloc[s * shard:(s + 1) * shard]
            texts = part["post_text"].tolist()
            chunks = [texts[i:i + CHUNK] for i in range(0, len(texts), CHUNK)]
            mats = list(ex.map(work, chunks))
            M = np.vstack(mats) if mats else np.zeros((0, len(COLS)), dtype=np.uint32)
            tbl = pd.DataFrame(M, columns=COLS)
            tbl.insert(0, "text_id", part["text_id"].values)
            tbl.to_parquet(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            texts_done += len(texts)
            el = time.time() - t_start
            rate = texts_done / max(el, 1e-9)
            remaining = (n_sh - s - 1) * shard
            log(f"  shard {s + 1}/{n_sh}: {len(texts):,} texts, {int(M[:, IX['tokens']].sum()):,} tokens  "
                f"[{rate:,.0f} texts/s, ETA {remaining / max(rate, 1e-9) / 60:.0f} min]")
    if done_before:
        log(f"  {done_before} shard(s) were already finished and were skipped")


def merge(df):
    files = sorted(glob.glob(os.path.join(SHARD_DIR, "pos_*.parquet")))
    parts = [pd.read_parquet(f) for f in files]
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(df), f"merged {len(out):,} rows but expected {len(df):,}; delete pos_shards and rerun"
    assert out["text_id"].is_unique
    out.to_parquet(OUT, index=False)
    return out


def selftest():
    """Checks the feature logic on sentences with known structure. Run with --selftest."""
    _init()
    cases = [
        ("The report was written by the team.", {"passives": 1, "by_passives": 1, "agentless_passives": 0, "past_tense": 1, "articles": 2}),
        ("The report was written.", {"passives": 1, "agentless_passives": 1, "by_passives": 0}),
        ("I have finished the work and she is running late.", {"perfect_aspect": 1, "progressive_aspect": 1, "pron_i": 1, "pron_she": 1, "clausal_coord": 1}),
        ("I think that we should go.", {"that_clauses": 1, "that_deletion": 0, "pron_i": 1, "pron_we": 1}),
        ("I think we should go.", {"that_deletion": 1, "that_clauses": 0}),
        ("The man who called yesterday wants to speak to you.", {"wh_relatives": 1, "to_clauses": 1, "pron_you": 1}),
        ("Running quickly, he fell.", {"participial_clauses": 1, "pron_he": 1}),
        ("Cats and dogs are lovely pets.", {"phrasal_coord": 1, "attributive_adj": 1, "predicative_adj": 0}),
        ("The sky is blue.", {"predicative_adj": 1, "attributive_adj": 0}),
        ("Who are you talking to?", {"stranded_prep": 1}),
        ("Try to quickly finish it.", {"split_infinitives": 1}),
        ("Stop that now!", {"imperatives": 1}),
        ("Wow, the organisation showed great commitment.", {"interjections": 1, "nominalizations_tag": 2}),
    ]
    bad = 0
    for text, expect in cases:
        out = np.zeros(len(COLS), dtype=np.uint32)
        features(_NLP(text), out)
        for k, v in expect.items():
            got = int(out[IX[k]])
            flag = "ok " if got == v else "BAD"
            bad += got != v
            print(f"  {flag} {k:22s} expected {v} got {got}   | {text}")
    print(f"selftest: {bad} mismatch(es). The parser is statistical, so a small number of misses on hard cases is expected; "
          f"a miss on passives, articles, pronouns or tense indicates a bug.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="random sample of N unique texts (testing)")
    ap.add_argument("--shard", type=int, default=100_000, help="texts per shard file")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--bench", type=int, default=None, help="time N texts on one worker and estimate the full run")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    t0 = time.time()
    workers = a.workers or max(1, min(14, (os.cpu_count() or 4) - 1))
    df = load_texts(a.limit)
    log(f"{len(df):,} unique texts; workers={workers}; model={MODEL}")
    if a.bench:
        _init()
        sample = df.sample(n=min(a.bench, len(df)), random_state=1)["post_text"].tolist()
        t1 = time.time()
        M = work(sample)
        el = time.time() - t1
        toks = int(M[:, IX["tokens"]].sum())
        log(f"bench: {len(sample):,} texts, {toks:,} tokens in {el:.0f}s on ONE worker = {len(sample)/el:,.0f} texts/s, {toks/el:,.0f} tokens/s")
        log(f"  full run estimate with {workers} workers: {len(df)/ (len(sample)/el) / workers / 60:.0f} min (parallel efficiency assumed 1.0; expect 10 to 30% slower)")
        return
    run_shards(df, workers, a.shard, t0)
    out = merge(df)
    tok = int(out["tokens"].sum())
    meta = {"created": datetime.now().isoformat(), "model": MODEL, "n_texts": len(out), "tokens": tok, "columns": COLS,
            "upos": UPOS, "ptb": PTB, "grammatical": GRAM, "pronoun_sets": PRON, "cleaning": "URLs, @-mentions, #hashtags removed; curly apostrophes normalised"}
    try:
        import spacy
        meta["spacy_version"] = spacy.__version__
        meta["model_version"] = spacy.load(MODEL, exclude=["ner", "lemmatizer", "parser", "tagger", "tok2vec", "attribute_ruler"]).meta.get("version")
    except Exception:
        pass
    json.dump(meta, open(META_OUT, "w"), indent=1)
    log(f"wrote {OUT} ({len(out):,} texts, {tok:,} tokens) and {META_OUT} in {(time.time()-t0)/60:.1f} min")
    log(f"  mean tokens per text {tok/len(out):.1f}; passives per 1000 tokens {1000*out['passives'].sum()/tok:.2f}; "
        f"nominalisations per 1000 {1000*out['nominalizations_tag'].sum()/tok:.2f}; first person per 1000 {1000*out['pron_i'].sum()/tok:.2f}")


if __name__ == "__main__":
    main()
