"""
build_filter_layer.py: row-level quality flags for the stylometric suite.

Writes stylo_row_flags.parquet (one row per post) with:
  lang          majority vote of up to three off-the-shelf language identifiers on lightly cleaned text
                (Lui and Baldwin 2014, "Accurate language identification of Twitter messages": vote of
                CLD2, langid.py and LangDetect; 'und' when there is no majority). Here: fastText lid.176
                (Joulin et al. 2017), langid.py (Lui and Baldwin 2012; the py3langid build), and CLD2 (pycld2).
                LangDetect is used as the third voter if CLD2 is not installed.
  lang_votes    the individual votes, e.g. "en|en|es"
  n_voters      how many identifiers were available (the vote needs at least two)
  rt            the post starts with "RT @" (a retweet; not the author's own text; Rangel and Rosso 2019)
  template      the author posted some 5-token window at least --template-min times (default 10)
                (Lucy and Bamman 2021: repeated-window filter for bots and templated posting)
  dup_rows      how many rows in the dataset share this exact text (1 = unique)
  dup_author    how many rows by the SAME author share this exact text
and stylo_filter_summary.txt with per-step counts (the methods-section norm).

The main script (build_stylometry.py --filter) drops rows that are retweets, templated, or whose language
vote is a non-English language, and reports exactly how many rows each rule removed.

Inputs: stylo_cache_cols.parquet (written by build_stylometry.py on its first full run).

USAGE
  pip install fasttext-predict py3langid pycld2        (pycld2 needs a C++ compiler; if it fails: pip install langdetect)
  curl -L -o lid.176.ftz https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz
  python build_filter_layer.py
"""

import argparse, hashlib, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import numpy as np
import pandas as pd

CACHE_PQ = "stylo_cache_cols.parquet"
OUT = "stylo_row_flags.parquet"
SUMMARY = "stylo_filter_summary.txt"
FT_MODEL = "lid.176.ftz"
CHUNK = 20_000

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")
RT_RE = re.compile(r"^\s*RT\s+@")
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
WS_RE = re.compile(r"\s+")

_ID = {}


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def light_clean(t):
    """Lui and Baldwin 2014 'light cleaning': strip URLs, @-mentions, #hashtags, the RT marker and emoji."""
    t = RT_RE.sub(" ", t)
    t = URL_RE.sub(" ", t); t = MENTION_RE.sub(" ", t); t = HASHTAG_RE.sub(" ", t); t = EMOJI_RE.sub(" ", t)
    return WS_RE.sub(" ", t).strip()


def _init_lid():
    """Load whichever identifiers are installed, once per worker."""
    global _ID
    _ID = {}
    try:
        import fasttext
        if os.path.exists(FT_MODEL):
            _ID["fasttext"] = fasttext.load_model(FT_MODEL)
    except Exception:
        pass
    try:
        import py3langid as langid
        _ID["langid"] = langid
    except Exception:
        try:
            import langid
            _ID["langid"] = langid
        except Exception:
            pass
    try:
        import pycld2
        _ID["cld2"] = pycld2
    except Exception:
        try:
            from langdetect import detect, DetectorFactory
            DetectorFactory.seed = 0
            _ID["langdetect"] = detect
        except Exception:
            pass


def _vote(text):
    votes = []
    if "fasttext" in _ID:
        try:
            lab = _ID["fasttext"].predict(text.replace("\n", " "), k=1)[0][0]
            votes.append(lab.replace("__label__", ""))
        except Exception:
            votes.append("und")
    if "langid" in _ID:
        try:
            votes.append(_ID["langid"].classify(text)[0])
        except Exception:
            votes.append("und")
    if "cld2" in _ID:
        try:
            r = _ID["cld2"].detect(text)
            votes.append(r[2][0][1] if r[0] else "und")
        except Exception:
            votes.append("und")
    elif "langdetect" in _ID:
        try:
            votes.append(_ID["langdetect"](text))
        except Exception:
            votes.append("und")
    votes = [v.split("-")[0].lower() for v in votes]
    best, n = "und", 0
    for v in set(votes):
        if v != "und" and votes.count(v) > n:
            best, n = v, votes.count(v)
    lang = best if n * 2 > len(votes) else "und"            # strict majority
    return lang, "|".join(votes)


def lid_chunk(texts):
    out = []
    for t in texts:
        c = light_clean(t or "")
        if len(WORD_RE.findall(c)) < 3:
            out.append(("und", "|".join(["short"] * max(len(_ID), 1))))
        else:
            out.append(_vote(c))
    return out


def ngram_keys(texts, authors, n=5):
    """uint64 keys of (author, 5-token window) pairs, one set per post (duplicates within a post collapsed)."""
    keys = []
    for t, a in zip(texts, authors):
        toks = WORD_RE.findall((t or "").lower())
        if len(toks) < n:
            keys.append(np.zeros(0, dtype=np.uint64)); continue
        ah = int.from_bytes(hashlib.blake2b(str(a).encode(), digest_size=4).digest(), "little")
        ks = {int.from_bytes(hashlib.blake2b(" ".join(toks[i:i + n]).encode(), digest_size=4).digest(), "little") for i in range(len(toks) - n + 1)}
        keys.append((np.fromiter(ks, dtype=np.uint64, count=len(ks)) << np.uint64(32)) | np.uint64(ah))
    return keys


def ngram_chunk_counts(item):
    texts, authors = item
    ks = ngram_keys(texts, authors)
    allk = np.concatenate(ks) if ks else np.zeros(0, dtype=np.uint64)
    if not len(allk):
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    u, c = np.unique(allk, return_counts=True)
    return u, c


def ngram_chunk_flag(item):
    texts, authors, flagged = item
    out = np.zeros(len(texts), dtype=bool)
    for i, k in enumerate(ngram_keys(texts, authors)):
        if len(k):
            p = np.searchsorted(flagged, k)
            p = np.minimum(p, len(flagged) - 1)
            out[i] = bool((flagged[p] == k).any()) if len(flagged) else False
    return out


def chunks(lst, size=CHUNK):
    return [lst[i:i + size] for i in range(0, len(lst), size)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template-min", type=int, default=10, help="an author repeating a 5-token window this many times flags those posts")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="random sample of rows (testing)")
    a = ap.parse_args()
    t0 = time.time()
    workers = a.workers or max(1, min(14, (os.cpu_count() or 4) - 1))
    if not os.path.exists(CACHE_PQ):
        sys.exit(f"{CACHE_PQ} not found; run build_stylometry.py once without --reuse first.")
    cols = ["post_id", "text_id", "post_text", "platform"]
    import pyarrow.parquet as pq
    have = pq.ParquetFile(CACHE_PQ).schema_arrow.names
    if "profile_id" in have:
        cols.append("profile_id")
    df = pd.read_parquet(CACHE_PQ, columns=cols)
    if a.limit:
        df = df.sample(n=min(a.limit, len(df)), random_state=0).reset_index(drop=True)
    df["post_text"] = df["post_text"].fillna("").astype(str)
    if "profile_id" not in df:
        df["profile_id"] = "<unknown>"
    df["profile_id"] = df["profile_id"].fillna("<unknown>").astype(str)
    log(f"{len(df):,} rows, {df['text_id'].nunique():,} unique texts; workers={workers}")

    # 1. language vote on unique texts
    _init_lid()
    names = list(_ID)
    if len(names) < 2:
        sys.exit(f"only {names} available; the vote needs at least two identifiers (see the docstring for installs)")
    log(f"language identifiers: {names}")
    uniq = df.drop_duplicates("text_id")[["text_id", "post_text"]].reset_index(drop=True)
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_lid) as ex:
        res = []
        for r in ex.map(lid_chunk, chunks(uniq["post_text"].tolist())):
            res.extend(r)
    uniq["lang"] = [r[0] for r in res]; uniq["lang_votes"] = [r[1] for r in res]
    uniq["n_voters"] = len(names)
    log(f"  language vote done [{time.time()-t0:.0f}s]")
    df = df.merge(uniq[["text_id", "lang", "lang_votes", "n_voters"]], on="text_id", how="left")

    # 2. retweets
    df["rt"] = df["post_text"].str.match(r"^\s*RT\s+@").astype(bool)

    # 3. duplicates
    vc = df["text_id"].map(df["text_id"].value_counts())
    df["dup_rows"] = vc.astype(np.int32)
    df["dup_author"] = df.groupby(["profile_id", "text_id"])["text_id"].transform("size").astype(np.int32)

    # 4. templated posting: author-level repeated 5-token windows
    log("template filter: counting author 5-token windows ...")
    items = [(c, d) for c, d in zip(chunks(df["post_text"].tolist()), chunks(df["profile_id"].tolist()))]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(ngram_chunk_counts, items))
    keys = np.concatenate([p[0] for p in parts]); cnts = np.concatenate([p[1] for p in parts]); del parts
    order = np.argsort(keys, kind="stable"); keys, cnts = keys[order], cnts[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    tot = np.add.reduceat(cnts, starts)
    flagged = keys[starts][tot >= a.template_min]
    log(f"  {len(starts):,} distinct (author, window) pairs; {len(flagged):,} repeated >= {a.template_min} times")
    del keys, cnts, order, starts, tot
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        fl = list(ex.map(ngram_chunk_flag, [(c, d, flagged) for c, d in items]))
    df["template"] = np.concatenate(fl) if fl else np.zeros(len(df), bool)
    log(f"  template flags done [{time.time()-t0:.0f}s]")

    out = df[["post_id", "text_id", "platform", "profile_id", "lang", "lang_votes", "n_voters", "rt", "template", "dup_rows", "dup_author"]]
    out.to_parquet(OUT, index=False)

    # summary
    L = [f"FILTER LAYER SUMMARY  {datetime.now().isoformat()}", f"rows={len(df):,} unique texts={len(uniq):,} identifiers={names}", ""]
    lv = df["lang"].value_counts()
    L.append("language vote (rows): " + "; ".join(f"{k} {v:,} ({v/len(df):.1%})" for k, v in lv.head(12).items()))
    non_en = ~df["lang"].isin(["en", "und"])
    L.append(f"non-English by majority vote: {int(non_en.sum()):,} rows ({non_en.mean():.1%}); undecided ('und', kept): {int((df['lang']=='und').sum()):,}")
    byp = df.groupby("platform").apply(lambda g: pd.Series({"non_en": (~g["lang"].isin(["en", "und"])).mean(), "und": (g["lang"] == "und").mean(), "rt": g["rt"].mean(), "template": g["template"].mean(), "dup_rows>1": (g["dup_rows"] > 1).mean()}))
    L.append("by platform:\n" + byp.to_string(float_format=lambda x: f"{x:.3%}"))
    agree = df["lang_votes"].str.split("|").map(lambda v: len(set(v)) == 1)
    L.append(f"all identifiers agree on {agree.mean():.1%} of rows")
    L.append(f"retweets: {int(df['rt'].sum()):,} rows ({df['rt'].mean():.2%})")
    L.append(f"templated (author repeats a 5-token window >= {a.template_min} times): {int(df['template'].sum()):,} rows ({df['template'].mean():.2%})")
    L.append(f"exact duplicate texts: {int((df['dup_rows'] > 1).sum()):,} rows share their text with another row; {int((df['dup_author'] > 1).sum()):,} rows are repeats by the same author")
    drop = non_en | df["rt"] | df["template"]
    L.append(f"rows the main script will drop with --filter (non-English majority OR retweet OR templated): {int(drop.sum()):,} ({drop.mean():.2%}); remaining {int((~drop).sum()):,}")
    ex_ = df[non_en].sample(min(20, int(non_en.sum())), random_state=0) if non_en.any() else df.head(0)
    L += ["", "20 random rows voted non-English (check these):"] + [f"  [{r.lang} {r.lang_votes}] {r.post_text[:140]!r}" for r in ex_.itertuples()]
    ex_ = df[df["template"]].sample(min(10, int(df["template"].sum())), random_state=0) if df["template"].any() else df.head(0)
    L += ["", "10 random templated rows:"] + [f"  [{r.profile_id}] {r.post_text[:140]!r}" for r in ex_.itertuples()]
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L[:12]))
    log(f"wrote {OUT} and {SUMMARY} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
