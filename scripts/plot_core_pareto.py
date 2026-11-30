#!/usr/bin/env python3
"""Plot the Study 3 core-architecture Pareto frontier in EmbeddingGemma space."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "runs/study3/report.heldout.core-prompt-grid-embeddinggemma-300m-d512.json"
OUTPUT = ROOT / "runs/study3/pareto-core-architectures-with-baselines.png"


# key: (architecture, training variant, inference condition, compact label)
RUNS = {
    "lora_grid_retrained_target_lm_source_free_n4": ("LoRA", "target-lm", "No source", "LA-T−"),
    "lora_grid_retrained_target_lm_source_n4": ("LoRA", "target-lm", "Source", "LA-T+"),
    "lora_grid_retrained_target_lm_paired_source_free_n4": ("LoRA", "target-lm-paired", "No source", "LA-P−"),
    "lora_grid_retrained_target_lm_paired_source_n4": ("LoRA", "target-lm-paired", "Source", "LA-P+"),
    "lora_grid_retrained_target_lm_aspect_aspect_only_n4": ("LoRA", "target-lm-aspect", "No source", "LA-A−"),
    "lora_grid_retrained_target_lm_aspect_aspect_source_n4": ("LoRA", "target-lm-aspect", "Source", "LA-A+"),
    "loreft_target_lm_source_free_n4": ("LoReFT", "target-lm", "No source", "LR-T−"),
    "loreft_target_lm_n4": ("LoReFT", "target-lm", "Source", "LR-T+"),
    "loreft_core_target_lm_paired_source_free_n4": ("LoReFT", "target-lm-paired", "No source", "LR-P−"),
    "loreft_target_lm_paired_legacy_n4": ("LoReFT", "target-lm-paired", "Source", "LR-P+"),
    "loreft_core_target_lm_aspect_aspect_only_n4": ("LoReFT", "target-lm-aspect", "No source", "LR-A−"),
    "loreft_core_target_lm_aspect_aspect_source_n4": ("LoReFT", "target-lm-aspect", "Source", "LR-A+"),
    "soft_prompt_grid_retrained_target_lm_source_free_n4": ("Soft prompt", "target-lm", "No source", "SP-T−"),
    "soft_prompt_grid_retrained_target_lm_source_n4": ("Soft prompt", "target-lm", "Source", "SP-T+"),
    "soft_prompt_grid_retrained_target_lm_paired_source_free_n4": ("Soft prompt", "target-lm-paired", "No source", "SP-P−"),
    "soft_prompt_grid_retrained_target_lm_paired_source_n4": ("Soft prompt", "target-lm-paired", "Source", "SP-P+"),
    "soft_prompt_grid_retrained_target_lm_aspect_aspect_only_n4": ("Soft prompt", "target-lm-aspect", "No source", "SP-A−"),
    "soft_prompt_grid_retrained_target_lm_aspect_aspect_source_n4": ("Soft prompt", "target-lm-aspect", "Source", "SP-A+"),
    "steering_core_target_lm_source_free_n4": ("Additive steering", "target-lm", "No source", "ST-T−"),
    "steering_steer_target_lm": ("Additive steering", "target-lm", "Source", "ST-T+"),
    "steering_core_target_lm_paired_source_free_n4": ("Additive steering", "target-lm-paired", "No source", "ST-P−"),
    "steering_steer_target_lm_paired": ("Additive steering", "target-lm-paired", "Source", "ST-P+"),
    "steering_core_target_lm_aspect_aspect_only_n4": ("Additive steering", "target-lm-aspect", "No source", "ST-A−"),
    "steering_core_target_lm_aspect_aspect_source_n4": ("Additive steering", "target-lm-aspect", "Source", "ST-A+"),
}

BASELINES = [
    ("Identity", "B-I", 1.000, 1.000, 1.000, 0.246, 0.097, 0.448),
    ("Shuffle control", "B-S", 0.608, 0.590, 0.622, 0.414, 0.209, 0.591),
    ("Target sample", "B-T", 0.732, 0.697, 0.763, 0.151, 0.073, 0.242),
]

COLORS = {
    "LoRA": "#1f77b4",
    "LoReFT": "#ff7f0e",
    "Soft prompt": "#2ca02c",
    "Additive steering": "#d62728",
    "Baseline": "#4d4d4d",
}


def load_points() -> list[dict]:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    points = []
    for key, (architecture, variant, condition, label) in RUNS.items():
        row = report["table"][key]
        source = row["semantic.source_similarity"]
        trm = row["trm.trm"]
        points.append(
            {
                "name": f"{architecture}, {variant}, {condition.lower()}",
                "architecture": architecture,
                "variant": variant,
                "condition": condition,
                "label": label,
                "x": source["mean"],
                "xlo": source["ci_low"],
                "xhi": source["ci_high"],
                "y": trm["mean"],
                "ylo": trm["ci_low"],
                "yhi": trm["ci_high"],
            }
        )
    for name, label, x, xlo, xhi, y, ylo, yhi in BASELINES:
        points.append(
            {
                "name": name,
                "architecture": "Baseline",
                "variant": "baseline",
                "condition": "Baseline",
                "label": label,
                "x": x,
                "xlo": xlo,
                "xhi": xhi,
                "y": y,
                "ylo": ylo,
                "yhi": yhi,
            }
        )
    return points


def pareto_front(points: list[dict]) -> list[dict]:
    """Return points not dominated under higher-x and lower-y preference."""
    frontier = []
    for point in points:
        dominated = any(
            other is not point
            and other["x"] >= point["x"]
            and other["y"] <= point["y"]
            and (other["x"] > point["x"] or other["y"] < point["y"])
            for other in points
        )
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda item: item["x"])


def marker_for(point: dict) -> str:
    if point["architecture"] == "Baseline":
        return "D"
    return {
        "target-lm": "o",
        "target-lm-paired": "s",
        "target-lm-aspect": "^",
    }[point["variant"]]


def draw_points(ax, points: list[dict]) -> None:
    for point in points:
        color = COLORS[point["architecture"]]
        marker = marker_for(point)
        source_filled = point["condition"] in {"Source", "Baseline"}
        ax.scatter(
            point["x"],
            point["y"],
            marker=marker,
            s=72,
            facecolor=color if source_filled else "white",
            edgecolor=color,
            linewidth=1.7,
            alpha=0.9,
            zorder=3,
        )


def main() -> None:
    points = load_points()
    frontier = [
        point
        for point in pareto_front(points)
        if point["label"] not in {"B-T", "B-I"}
    ]
    frontier.append(next(point for point in points if point["label"] == "LR-T−"))
    frontier.sort(key=lambda point: point["x"])

    fig, ax = plt.subplots(figsize=(10, 12), dpi=180)
    fig.suptitle(
        "Pareto frontier: source similarity vs. TRM",
        fontsize=17,
        fontweight="bold",
        y=0.965,
    )
    ax.set_title(
        "EmbeddingGemma-300M (512d) · higher source cosine and lower TRM are preferred",
        fontsize=10,
        color="#444444",
        pad=14,
    )

    draw_points(ax, points)
    ax.plot(
        [point["x"] for point in frontier],
        [point["y"] for point in frontier],
        color="#111111",
        linewidth=1.5,
        zorder=4,
    )
    ax.grid(True, color="#d8d8d8", linewidth=0.7, alpha=0.75)
    ax.set_xlim(0.58, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Source cosine similarity  →  higher is better", fontsize=12)
    ax.set_ylabel("TRM  →  lower is better", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.985,
        0.035,
        "preferred direction  ↘",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color="#444444",
    )
    baseline_labels = {
        "B-T": ("Target sample", (-30, -20)),
        "B-I": ("Identity", (-48, 12)),
    }
    for point in points:
        if point["label"] not in baseline_labels:
            continue
        text, offset = baseline_labels[point["label"]]
        ax.annotate(
            text,
            (point["x"], point["y"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color=COLORS[point["architecture"]],
            fontweight="bold",
        )

    architecture_handles = [
        Line2D(
            [0], [0], marker="D" if architecture == "Baseline" else "o",
            linestyle="none", color=color,
            markerfacecolor=color, markersize=7, label=architecture,
        )
        for architecture, color in COLORS.items()
    ]
    variant_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", color="#555555",
            markerfacecolor="none", markersize=7, label="target-lm",
        ),
        Line2D(
            [0], [0], marker="s", linestyle="none", color="#555555",
            markerfacecolor="none", markersize=7, label="target-lm-paired",
        ),
        Line2D(
            [0], [0], marker="^", linestyle="none", color="#555555",
            markerfacecolor="none", markersize=7, label="target-lm-aspect",
        ),
    ]
    condition_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", color="#555555",
            markerfacecolor="white", markeredgewidth=1.4, markersize=7,
            label="Hollow: no source post",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="none", color="#555555",
            markerfacecolor="#555555", markersize=7, label="Filled: source post included",
        ),
        Line2D(
            [0], [0], color="#111111", linestyle="-", linewidth=1.8,
            label="Pareto frontier (means)",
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
        0.075,
        "Color = architecture · marker shape = training variant · fill = source-post condition.",
        ha="center",
        fontsize=8.5,
    )
    fig.text(
        0.5,
        0.055,
        "The frontier is based on point estimates. Baselines were supplied separately and were "
        "not recomputed on the 24-system common-cell intersection.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0.055, 0.13, 0.985, 0.94))
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
