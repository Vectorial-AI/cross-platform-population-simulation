"""Plot existing source-conditioned LoReFT results on the original dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/study3"
REPORT = RUN / "report.heldout.extended-methods-embeddinggemma-300m-d512.json"
NAMES = {
    "loreft_target_lm_n4": ("target-lm", "C0", "o"),
    "loreft_target_lm_paired_legacy_n4": ("target-lm-paired", "C1", "o"),
    "loreft_core_target_lm_aspect_aspect_source_n4": ("target-lm-aspect", "C2", "o"),
    "identity": ("identity (source copy)", "C4", "s"),
    "shuffle_control": ("shuffle (wrong topic)", "C5", "s"),
    "target_sample": ("target sample (authentic-post control)", "C6", "s"),
}


def main():
    report = json.loads(REPORT.read_text())
    space = report["embedding_space"]
    assert space["model"] == "google/embeddinggemma-300m" and space["dim"] == 512
    scores = report["per_cell"]

    def available(name):
        x, y = scores[f"{name}.semantic"], scores[f"{name}.trm"]
        return {
            c
            for c in x.keys() & y.keys()
            if np.isfinite(x[c]["source_similarity"]) and np.isfinite(y[c]["trm"])
        }

    common = set.intersection(*(available(n) for n in NAMES if n.startswith("loreft")))
    if not common:
        raise ValueError("No common finite system cells")
    summary = {
        "source_report": str(REPORT),
        "embedding_space": space,
        "common_system_cells": sorted(common),
        "points": {},
    }
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, (label, color, marker) in NAMES.items():
        cells = sorted(common & available(name))
        if not cells:
            raise ValueError(f"No reference coverage for {name}")
        mean = np.array(
            [
                [
                    scores[f"{name}.semantic"][c]["source_similarity"],
                    scores[f"{name}.trm"][c]["trm"],
                ]
                for c in cells
            ]
        ).mean(axis=0)
        summary["points"][name] = {"mean": mean.tolist(), "n_cells": len(cells), "cells": cells}
        ax.scatter(*mean, marker=marker, s=45, color=color, label=f"{label} (n={len(cells)})")
    ax.set_title("LinkedIn → Reddit · original dataset · LoReFT")
    ax.set_xlabel("Source cosine similarity ↑")
    ax.set_ylabel("Target TRM ↓")
    ax.margins(0.15)
    ax.grid(alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle(
        "Cosine distance in EmbeddingGemma-300m, 512 dimensions\n"
        "Cell means; confidence intervals omitted; common system cells"
    )
    fig.tight_layout(rect=(0, 0.19, 1, 0.91))
    stem = "old-data-loreft-source-cosine-vs-target-trm-no-ci"
    for ext in ("png", "pdf"):
        fig.savefig(RUN / f"{stem}.{ext}", dpi=180)
    (RUN / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    plt.close(fig)
    print(json.dumps(summary["points"], indent=2))


if __name__ == "__main__":
    main()
