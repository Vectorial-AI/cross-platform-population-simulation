"""Derive V4 comparisons from common finite cells, with cell-bootstrap intervals."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from transfer_eval.data.v4 import SEED, STYLES, VARIANTS

SYSTEMS = tuple(f"loreft_{v}_{s}" for v in VARIANTS for s in STYLES)
CONTROLS = ("identity", "shuffle_control", "target_sample")


def summarize(report):
    space = report["embedding_space"]
    if space["model"] != "google/embeddinggemma-300m" or space["dim"] != 512:
        raise ValueError("V4 requires EmbeddingGemma-300m at 512 dimensions")
    scores = report["per_cell"]
    result = dict(
        embedding_space=space,
        pairwise_distance="cosine",
        comparisons={},
        resolution=[],
        target_sample_role="Calibration with overlap with the scored reference pool",
    )
    metric_scores = [
        (m, s)
        for m in ("semantic", "trm", "degeneracy")
        for s in sorted(
            {
                k
                for name in SYSTEMS
                for row in scores[f"{name}.{m}"].values()
                for k in row
                if not k.startswith("n_") and "__" not in k
            }
        )
    ]
    for metric, score in metric_scores:

        def available(name, metric=metric, score=score):
            return {
                c
                for c, row in scores[f"{name}.{metric}"].items()
                if row.get(score) is not None and np.isfinite(row[score])
            }

        common = set.intersection(*(available(name) for name in SYSTEMS))
        entries = {}
        for name in SYSTEMS + CONTROLS:
            cells = sorted(common & available(name))
            values = np.array([scores[f"{name}.{metric}"][c][score] for c in cells])
            if not cells:
                entries[name] = dict(n_cells=0, mean=None, low=None, high=None)
                continue
            rng = np.random.default_rng(SEED)
            boots = values[rng.integers(0, len(cells), (2000, len(cells)))].mean(axis=1)
            entries[name] = dict(
                n_cells=len(cells),
                cell_ids=cells,
                mean=float(values.mean()),
                low=float(np.quantile(boots, 0.025)),
                high=float(np.quantile(boots, 0.975)),
            )
        key = f"{metric}.{score}"
        result["comparisons"][key] = dict(common_system_cells=sorted(common), columns=entries)
        for a, b in itertools.combinations(SYSTEMS, 2):
            x, y = entries[a], entries[b]
            resolved = bool(
                x["n_cells"] and y["n_cells"] and (x["high"] < y["low"] or y["high"] < x["low"])
            )
            result["resolution"].append(dict(metric=key, a=a, b=b, resolved=resolved))
    return result


def plot(summary, path, *, show_ci=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = summary["comparisons"]["semantic.source_similarity"]
    y = summary["comparisons"]["trm.trm"]
    # A single plot must use the same cells on both axes as well as all columns.
    if x["common_system_cells"] != y["common_system_cells"]:
        raise ValueError(
            "Axes have different common cells; inspect missing coverage before plotting"
        )
    labels = {
        "identity": "identity (source copy)",
        "shuffle_control": "shuffle (wrong cell)",
        "target_sample": "target sample (scored-pool calibration)",
    }
    fig, ax = plt.subplots(figsize=(11, 8))
    for i, name in enumerate(SYSTEMS + CONTROLS):
        a, b = x["columns"][name], y["columns"][name]
        if not a["n_cells"] or not b["n_cells"]:
            raise ValueError(f"Missing plot coverage: {name}")
        label = labels.get(name, name.removeprefix("loreft_")) + f" (n={a['n_cells']})"
        marker = "o" if name in SYSTEMS else "s"
        color = f"C{i % 10}"
        if show_ci:
            ax.errorbar(
                a["mean"],
                b["mean"],
                xerr=[[max(0, a["mean"] - a["low"])], [max(0, a["high"] - a["mean"])]],
                yerr=[[max(0, b["mean"] - b["low"])], [max(0, b["high"] - b["mean"])]],
                fmt=marker,
                color=color,
                capsize=3,
                label=label,
            )
        else:
            ax.scatter(a["mean"], b["mean"], marker=marker, color=color, s=95, label=label)
    ax.set(
        xlabel="Source cosine similarity ↑",
        ylabel="Target TRM ↓",
        title=(
            "V4 audience holdout: cosine distance, EmbeddingGemma-300m, 512 dimensions\n"
            + ("95% cell-bootstrap intervals" if show_ci else "Cell means; intervals omitted")
        ),
    )
    ax.margins(0.15)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(
        (args.run_dir / "evaluation/report.test.embeddinggemma-300m-d512.json").read_text()
    )
    summary = summarize(report)
    (args.run_dir / "comparison.embeddinggemma-300m-d512.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    plot(summary, args.run_dir / "source-cosine-vs-trm-embeddinggemma-300m-d512")
