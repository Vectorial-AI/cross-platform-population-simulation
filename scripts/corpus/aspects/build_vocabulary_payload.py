"""
build_vocabulary_payload.py
---------------------------
Builds a vocabulary payload from completed Pass 1+2 outputs.
No Pass 3 required -- platform rates are null, to be filled later.

Structure (Option B -- delta encoding):
{
  "meta": {
    "n_domains": 7,
    "n_audiences": 29,
    "n_axt_cells": 12532,
    "pass3_complete": false
  },
  "domains": {
    "<domain>": {
      "aspects": [{"label": "...", "description": "..."}],
      "li_signature": null,
      "rd_signature": null
    }
  },
  "audiences": {
    "<audience>": {
      "aspects": [{"label": "...", "description": "..."}],
      "li_signature": null,
      "rd_signature": null
    }
  },
  "audience_x_topic": {
    "<audience>": {
      "<topic>": {
        "delta_aspects": [aspects NOT in parent audience vocabulary],
        "shared_aspects": [aspects also in parent audience vocabulary],
        "n_posts": int,
        "li_signature": null,
        "rd_signature": null
      }
    }
  }
}

Run from: the aspects_v4/ working directory
"""

import json
import re
from pathlib import Path

DOMAIN_DIR   = Path("by_domain")
AUDIENCE_DIR = Path("by_audience")
AXT_DIR      = Path("by_audience_topic")
OUTPUT_PATH  = Path("vocabulary_payload_v4.json")


def safe_id(s):
    return re.sub(r"[^\w\-]", "_", s)[:60]


def load_domain_vocabs():
    vocabs = {}
    for fpath in sorted(DOMAIN_DIR.glob("*.json")):
        data   = json.loads(fpath.read_text(encoding="utf-8"))
        domain = data.get("domain", fpath.stem)
        vocabs[domain] = data.get("aspects", [])
    return vocabs


def load_audience_vocabs():
    vocabs = {}
    for fpath in sorted(AUDIENCE_DIR.glob("*.json")):
        data = json.loads(fpath.read_text(encoding="utf-8"))
        aud  = data.get("audience", fpath.stem.replace("_", " "))
        vocabs[aud] = data.get("dimensions", [])
    return vocabs


def load_axt_cells(audience_vocabs):
    cells = {}
    total = 0
    delta_total = 0

    for aud_dir in sorted(AXT_DIR.iterdir()):
        if not aud_dir.is_dir():
            continue

        # Match audience name from directory
        aud_dir_name = aud_dir.name
        aud_name = None
        for aud in audience_vocabs:
            if safe_id(aud) == aud_dir_name or aud_dir_name in safe_id(aud):
                aud_name = aud
                break
        if not aud_name:
            # Try looser match
            for aud in audience_vocabs:
                if aud_dir_name.lower().replace("_", " ") in aud.lower():
                    aud_name = aud
                    break
        if not aud_name:
            aud_name = aud_dir_name.replace("_", " ")

        parent_labels = {d["label"].strip().lower()
                         for d in audience_vocabs.get(aud_name, [])}

        cells[aud_name] = {}

        for fpath in sorted(aud_dir.glob("*.json")):
            data  = json.loads(fpath.read_text(encoding="utf-8"))
            topic = data.get("topic", fpath.stem.replace("_", " "))
            dims  = data.get("dimensions", [])

            delta  = []
            shared = []
            for dim in dims:
                lbl = dim["label"].strip().lower()
                if lbl in parent_labels:
                    shared.append(dim)
                else:
                    delta.append(dim)

            cells[aud_name][topic] = {
                "delta_aspects":  delta,
                "shared_aspects": shared,
                "n_posts":        data.get("n_posts", 0),
                "li_signature":   None,
                "rd_signature":   None,
            }
            total      += len(dims)
            delta_total += len(delta)

    return cells, total, delta_total


def main():
    print("Loading domain vocabularies...")
    domain_vocabs = load_domain_vocabs()
    print(f"  {len(domain_vocabs)} domains")

    print("Loading audience vocabularies...")
    audience_vocabs = load_audience_vocabs()
    print(f"  {len(audience_vocabs)} audiences")

    print("Loading audience x topic cells...")
    axt_cells, total_aspects, delta_aspects = load_axt_cells(audience_vocabs)
    n_cells = sum(len(topics) for topics in axt_cells.values())
    print(f"  {n_cells} cells")
    print(f"  {total_aspects} total aspects across cells")
    print(f"  {delta_aspects} delta aspects ({delta_aspects/max(total_aspects,1)*100:.1f}% unique to cell)")
    print(f"  {total_aspects-delta_aspects} shared with parent audience vocabulary")

    # Build payload
    payload = {
        "meta": {
            "version":        "v4",
            "n_domains":      len(domain_vocabs),
            "n_audiences":    len(audience_vocabs),
            "n_axt_cells":    n_cells,
            "pass3_complete": False,
            "note":           "Platform signatures null pending Pass 3 completion",
        },
        "domains": {
            domain: {
                "aspects":       aspects,
                "li_signature":  None,
                "rd_signature":  None,
                "qu_signature":  None,
                "tw_signature":  None,
            }
            for domain, aspects in domain_vocabs.items()
        },
        "audiences": {
            aud: {
                "aspects":       dims,
                "li_signature":  None,
                "rd_signature":  None,
                "qu_signature":  None,
                "tw_signature":  None,
            }
            for aud, dims in audience_vocabs.items()
        },
        "audience_x_topic": axt_cells,
    }

    OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"\n{'='*60}")
    print(f"VOCABULARY PAYLOAD BUILT")
    print(f"  Output: {OUTPUT_PATH.resolve()}")
    print(f"  Size:   {size_mb:.1f} MB")
    print(f"  Domains:   {len(domain_vocabs)} ({sum(len(v) for v in domain_vocabs.values())} aspects)")
    print(f"  Audiences: {len(audience_vocabs)} ({sum(len(v) for v in audience_vocabs.values())} aspects)")
    print(f"  AxT cells: {n_cells} ({delta_aspects} delta + {total_aspects-delta_aspects} shared aspects)")
    print(f"\nPlatform signatures: null")
    print(f"{'='*60}")

    # Print a sample cell to show delta structure
    print(f"\nSAMPLE -- first AxT cell with highest delta:")
    best_aud, best_topic, best_delta = None, None, 0
    for aud, topics in axt_cells.items():
        for topic, cell in topics.items():
            if len(cell["delta_aspects"]) > best_delta:
                best_aud, best_topic, best_delta = aud, topic, len(cell["delta_aspects"])

    if best_aud:
        cell = axt_cells[best_aud][best_topic]
        print(f"  Audience: {best_aud}")
        print(f"  Topic:    {best_topic}")
        print(f"  Delta aspects ({len(cell['delta_aspects'])} unique to this cell):")
        for dim in cell["delta_aspects"][:5]:
            print(f"    [{dim['label']}]")
            print(f"      {dim['description'][:100]}")
        print(f"  Shared aspects ({len(cell['shared_aspects'])} also in audience vocab):")
        for dim in cell["shared_aspects"][:3]:
            print(f"    [{dim['label']}]")


if __name__ == "__main__":
    main()
