#!/usr/bin/env python3
"""Plot source-side against target-side cosine similarity and TRM.

Target-side values come from the frozen combined Study 3 report. Source-side
TRM is computed with the identical EmbeddingGemma space and TRM statistic,
using held-out LinkedIn posts from the same cell as the reference pool.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plot_extended_methods import COLORS, MARKERS, REPORT, ROOT, RUNS

from transfer_eval.features.embeddings import fit_embedding_space
from transfer_eval.metrics.trm import MIN_POOL, trm_permutation_test

DATA = ROOT / "data/study3"
RUN_DIR = ROOT / "runs/study3"
SOURCE_TRM_CACHE = RUN_DIR / "source-trm.extended-methods-embeddinggemma-300m-d512.json"
SOURCE_TRM_PLOT = RUN_DIR / "all-methods-source-trm-vs-target-trm.png"
COSINE_PLOT = RUN_DIR / "all-methods-source-cosine-vs-target-cosine.png"
BASELINES = {
    "identity": "Identity",
    "shuffle_control": "Shuffle control",
    "target_sample": "Target sample",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def method_metadata(name: str) -> tuple[str, str, str, str]:
    if name in RUNS:
        architecture, variant, condition = RUNS[name]
        return architecture, variant, condition, f"{architecture} · {variant} · {condition}"
    label = BASELINES[name]
    return "Baseline", "baseline", "Baseline", label


def source_pools() -> dict[str, list[str]]:
    pools: dict[str, list[str]] = defaultdict(list)
    for post in read_jsonl(DATA / "posts.heldout.jsonl"):
        if post["platform"] == "linkedin":
            pools[post["cell_id"]].append(post["text"])
    return dict(pools)


def output_pools(name: str) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = defaultdict(list)
    path = RUN_DIR / f"outputs.{name}.heldout.jsonl"
    for output in read_jsonl(path):
        text = output.get("output_text", "")
        if text and text.strip():
            pools[output["cell_id"]].append(text)
    return dict(pools)


def compute_source_trm(report: dict) -> dict:
    names = list(RUNS) + list(BASELINES)
    sources = source_pools()
    outputs = {name: output_pools(name) for name in names}

    # Sentence-transformer spaces do not fit on this corpus, but passing the
    # authentic posts mirrors the evaluator's construction exactly.
    corpus = [post["text"] for post in read_jsonl(DATA / "posts.heldout.jsonl")]
    cfg = report["config"]["eval"]
    space = fit_embedding_space(
        corpus,
        backend=cfg["embedding_backend"],
        dim=cfg["embedding_dim"],
        seed=cfg["seed"],
        model_name=cfg["embedding_model"],
        prompt_name=cfg["embedding_prompt"],
        batch_size=cfg["embedding_batch_size"],
    )

    values: dict[str, dict[str, float]] = {}
    for name in names:
        values[name] = {}
        for cell_id, generated in outputs[name].items():
            source = sources.get(cell_id, [])
            if len(generated) < MIN_POOL or len(source) < MIN_POOL:
                continue
            observed, _, _ = trm_permutation_test(
                space.encode(generated),
                space.encode(source),
                n_permutations=0,
                seed=cfg["seed"],
            )
            if np.isfinite(observed):
                values[name][cell_id] = float(observed)

    artifact = {
        "embedding_space": space.describe(),
        "split": "heldout",
        "source_platform": "linkedin",
        "definition": (
            "TRM between each generated pool and authentic held-out source-platform "
            "posts from the same audience-topic cell"
        ),
        "minimum_pool_size": MIN_POOL,
        "per_cell": values,
    }
    SOURCE_TRM_CACHE.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def mean_metric(report: dict, name: str, metric: str, field: str, cells: set[str]) -> float:
    by_cell = report["per_cell"][f"{name}.{metric}"]
    values = [by_cell[cell][field] for cell in sorted(cells) if cell in by_cell]
    return float(np.mean(values)) if values else float("nan")


def draw_plot(
    points: list[dict],
    output: Path,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    preferred: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 12), dpi=180)
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.965)
    ax.set_title(subtitle, fontsize=10, color="#444444", pad=14)

    for point in points:
        architecture = point["architecture"]
        baseline = architecture == "Baseline"
        color = COLORS[architecture]
        marker = "D" if baseline else MARKERS[point["variant"]]
        filled = baseline or point["condition"] == "Source"
        ax.scatter(
            point["x"],
            point["y"],
            marker=marker,
            s=76,
            facecolor=color if filled else "white",
            edgecolor=color,
            linewidth=1.7,
            alpha=0.9,
            zorder=3,
            clip_on=False,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, color="#d8d8d8", linewidth=0.7, alpha=0.75)
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.985,
        0.035 if preferred == "bottom-left" else 0.965,
        "preferred direction  ↙" if preferred == "bottom-left" else "preferred direction  ↗",
        transform=ax.transAxes,
        ha="right",
        va="bottom" if preferred == "bottom-left" else "top",
        fontsize=10,
        color="#444444",
    )

    offsets = {
        "Identity": (9, 7),
        "Shuffle control": (9, -15),
        "Target sample": (9, 7),
    }
    for point in points:
        if point["architecture"] != "Baseline":
            continue
        ax.annotate(
            point["label"],
            (point["x"], point["y"]),
            xytext=offsets[point["label"]],
            textcoords="offset points",
            fontsize=8.5,
            color=COLORS["Baseline"],
            fontweight="bold",
        )

    architecture_handles = [
        Line2D(
            [0],
            [0],
            marker="D" if architecture == "Baseline" else "o",
            linestyle="none",
            color=color,
            markerfacecolor=color,
            markersize=7,
            label=architecture,
        )
        for architecture, color in COLORS.items()
    ]
    variant_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="none",
            color="#555555",
            markerfacecolor="none",
            markersize=7,
            label=variant,
        )
        for variant, marker in MARKERS.items()
    ]
    condition_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color="#555555",
            markerfacecolor="white",
            markeredgewidth=1.4,
            markersize=7,
            label="Hollow: source post omitted",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color="#555555",
            markerfacecolor="#555555",
            markersize=7,
            label="Filled: source post included",
        ),
    ]
    ax.legend(
        handles=architecture_handles + variant_handles + condition_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.085),
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.066,
        "Color = architecture · marker shape = training variant · fill = inference condition.",
        ha="center",
        fontsize=8.5,
    )
    fig.text(
        0.5,
        0.047,
        "Points are unweighted cell means; confidence intervals and frontier lines are not shown.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0.055, 0.13, 0.985, 0.94))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def cosine_points(report: dict) -> list[dict]:
    common = set(report["common_cell_ids"]["semantic"])
    points = []
    for name in list(RUNS) + list(BASELINES):
        available = set(report["per_cell"].get(f"{name}.semantic", {}))
        cells = common & available
        if not cells:
            continue
        architecture, variant, condition, label = method_metadata(name)
        points.append(
            {
                "architecture": architecture,
                "variant": variant,
                "condition": condition,
                "label": label,
                "x": mean_metric(report, name, "semantic", "source_similarity", cells),
                "y": mean_metric(report, name, "semantic", "target_pool_similarity", cells),
                "n_cells": len(cells),
            }
        )
    return points


def trm_points(report: dict, source_trm: dict) -> tuple[list[dict], set[str]]:
    system_names = list(RUNS)
    target_common = set(report["common_cell_ids"]["trm"])
    source_common = set.intersection(
        *(set(source_trm["per_cell"][name]) for name in system_names)
    )
    common = target_common & source_common
    points = []
    for name in system_names + list(BASELINES):
        source_cells = set(source_trm["per_cell"].get(name, {}))
        target_cells = set(report["per_cell"].get(f"{name}.trm", {}))
        cells = common & source_cells & target_cells
        if not cells:
            continue
        architecture, variant, condition, label = method_metadata(name)
        points.append(
            {
                "architecture": architecture,
                "variant": variant,
                "condition": condition,
                "label": label,
                "x": float(np.mean([source_trm["per_cell"][name][c] for c in cells])),
                "y": mean_metric(report, name, "trm", "trm", cells),
                "n_cells": len(cells),
            }
        )
    return points, common


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    source_trm = (
        json.loads(SOURCE_TRM_CACHE.read_text(encoding="utf-8"))
        if SOURCE_TRM_CACHE.exists()
        else compute_source_trm(report)
    )

    cosine = cosine_points(report)
    draw_plot(
        cosine,
        COSINE_PLOT,
        "Source cosine vs. target cosine",
        "EmbeddingGemma-300M (512d) · higher is preferred on both axes",
        "Source cosine similarity  →  higher is better",
        "Target-pool cosine similarity  →  higher is better",
        "top-right",
    )

    trm, common = trm_points(report, source_trm)
    draw_plot(
        trm,
        SOURCE_TRM_PLOT,
        "Source TRM vs. target TRM",
        f"EmbeddingGemma-300M (512d) · {len(common)} common cells · lower is preferred on both axes",
        "Source TRM  →  lower is better",
        "Target TRM  →  lower is better",
        "bottom-left",
    )
    print(COSINE_PLOT)
    print(SOURCE_TRM_PLOT)
    print(f"source/target TRM common cells: {len(common)}")


if __name__ == "__main__":
    main()
