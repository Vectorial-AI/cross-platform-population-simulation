#!/usr/bin/env python
"""Plot target TRM against source cosine for the three V3 LoReFT variants."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/v3-loreft"
REPORT = RUN / "report.heldout.json"
OUTPUT = RUN / "loreft-trm-vs-source-cosine.png"
NAMES = {
    "loreft_target_lm": "target-lm",
    "loreft_target_lm_paired": "target-lm-paired",
    "loreft_target_lm_trait": "target-lm-trait",
}


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    points = []
    for key, label in NAMES.items():
        metrics = report["table"][key]
        points.append(
            (
                label,
                metrics["semantic.source_similarity"]["mean"],
                metrics["trm.trm"]["mean"],
            )
        )
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    colors = ["#2563eb", "#f97316", "#16a34a"]
    for (label, cosine, trm), color in zip(points, colors, strict=True):
        ax.scatter(cosine, trm, s=90, color=color, edgecolor="white", linewidth=1.2)
        ax.annotate(label, (cosine, trm), xytext=(7, 6), textcoords="offset points")
    xs = [point[1] for point in points]
    ys = [point[2] for point in points]
    xpad = max(max(xs) - min(xs), 0.02) * 0.15
    ypad = max(max(ys) - min(ys), 0.02) * 0.15
    ax.set_xlim(min(xs) - xpad, max(xs) + xpad)
    ax.set_ylim(min(ys) - ypad, max(ys) + ypad)
    ax.set_xlabel("Source cosine similarity (higher is better)")
    ax.set_ylabel("Target-distribution TRM (lower is better)")
    ax.set_title("V3 LinkedIn → Reddit LoReFT")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
