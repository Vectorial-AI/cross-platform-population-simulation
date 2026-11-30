"""Plot report-derived source cosine versus target TRM on common finite cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/v3-subset-study"
NAMES = {
    "loreft_target_lm": "target-lm",
    "loreft_target_lm_paired": "target-lm-paired",
    "loreft_target_lm_trait_full": "trait: full",
    "loreft_target_lm_trait_short": "trait: short",
    "identity": "identity (source copy)",
    "shuffle_control": "shuffle (wrong topic)",
    "target_sample": "target sample (scored-pool calibration)",
}


def points(report):
    scores = report["per_cell"]
    systems = [n for n in NAMES if n.startswith("loreft")]

    def available(name):
        x = scores[f"{name}.semantic"]
        y = scores[f"{name}.trm"]
        return {
            c
            for c in x.keys() & y.keys()
            if np.isfinite(x[c]["source_similarity"]) and np.isfinite(y[c]["trm"])
        }

    common = set.intersection(*(available(n) for n in systems))
    if not common:
        raise ValueError("No common finite system cells")
    result = {}
    for name in NAMES:
        cells = sorted(common & available(name))
        if not cells:
            raise ValueError(f"No reference coverage for {name}")
        values = np.array(
            [
                [
                    scores[f"{name}.semantic"][c]["source_similarity"],
                    scores[f"{name}.trm"][c]["trm"],
                ]
                for c in cells
            ]
        )
        rng = np.random.default_rng(20260722)
        boot = values[rng.integers(0, len(cells), (2000, len(cells)))].mean(axis=1)
        result[name] = dict(
            mean=values.mean(axis=0).tolist(),
            low=np.quantile(boot, 0.025, axis=0).tolist(),
            high=np.quantile(boot, 0.975, axis=0).tolist(),
            n_cells=len(cells),
        )
    return result


def main(show_ci=True, embedding_dim=256):
    for arm in ("linkedin_reddit", "four_platform"):
        reports = sorted(
            (RUN / arm).glob(f"*/report.heldout.embeddinggemma-300m-d{embedding_dim}.json")
        )
        expected = 1 if arm == "linkedin_reddit" else 12
        if len(reports) != expected:
            raise RuntimeError(f"{arm}: expected {expected} reports, got {len(reports)}")
        fig, axes = plt.subplots(
            1 if expected == 1 else 3,
            1 if expected == 1 else 4,
            figsize=(9, 6) if expected == 1 else (20, 14),
            squeeze=False,
        )
        summary = {}
        signature = None
        for ax, path in zip(axes.flat, reports, strict=True):
            report = json.loads(path.read_text())
            space = report["embedding_space"]
            if space["model"] != "google/embeddinggemma-300m" or space["dim"] != embedding_dim:
                raise ValueError("Report does not match requested embedding space")
            current = json.dumps(space, sort_keys=True)
            if signature is None:
                signature = current
            elif current != signature:
                raise ValueError("Embedding spaces differ")
            values = points(report)
            summary[path.parent.name] = values
            for index, (name, label) in enumerate(NAMES.items()):
                p = values[name]
                mean = np.array(p["mean"])
                style = dict(color=f"C{index}", label=f"{label} (n={p['n_cells']})")
                marker = "o" if index < 4 else "s"
                if show_ci:
                    low = np.array(p["low"])
                    high = np.array(p["high"])
                    ax.errorbar(
                        *mean,
                        xerr=[[mean[0] - low[0]], [high[0] - mean[0]]],
                        yerr=[[mean[1] - low[1]], [high[1] - mean[1]]],
                        fmt=marker,
                        capsize=3,
                        **style,
                    )
                else:
                    ax.scatter(*mean, marker=marker, s=45, **style)
            ax.set_title(path.parent.name.replace("_to_", " → "))
            ax.set_xlabel("Source cosine similarity ↑")
            ax.set_ylabel("Target TRM ↓")
            ax.margins(0.15)
            ax.grid(alpha=0.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2 if expected == 1 else 4)
        interval_label = (
            "95% cell-bootstrap intervals"
            if show_ci
            else "Cell means; confidence intervals omitted"
        )
        fig.suptitle(
            f"{arm}: cosine distance in EmbeddingGemma-300m, {embedding_dim} dimensions\n{interval_label}; shared cells across both axes and all systems"
        )
        fig.tight_layout(rect=(0, 0.19 if expected == 1 else 0.09, 1, 0.91))
        space_suffix = "" if embedding_dim == 256 else f"-embeddinggemma-300m-d{embedding_dim}"
        suffix = space_suffix + ("" if show_ci else "-no-ci")
        for extension in ("png", "pdf"):
            fig.savefig(RUN / f"{arm}-source-cosine-vs-target-trm{suffix}.{extension}", dpi=180)
        (RUN / f"{arm}-plot-data{space_suffix}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-ci", action="store_true", help="Render point-only copies of both figures"
    )
    parser.add_argument("--embedding-dim", type=int, default=512, choices=(256, 512))
    args = parser.parse_args()
    main(show_ci=not args.no_ci, embedding_dim=args.embedding_dim)
