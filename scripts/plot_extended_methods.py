#!/usr/bin/env python3
"""Plot every evaluated transfer architecture in EmbeddingGemma space."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
REPORT = (
    ROOT
    / "runs/study3/report.heldout.extended-methods-embeddinggemma-300m-d512.json"
)
OUTPUT = ROOT / "runs/study3/all-methods-source-similarity-vs-trm.png"


def architecture_runs(prefix: str, architecture: str) -> dict[str, tuple[str, str, str]]:
    return {
        f"{prefix}_target_lm_source_free_n4": (architecture, "target-lm", "No source"),
        f"{prefix}_target_lm_source_n4": (architecture, "target-lm", "Source"),
        f"{prefix}_target_lm_paired_source_free_n4": (
            architecture,
            "target-lm-paired",
            "No source",
        ),
        f"{prefix}_target_lm_paired_source_n4": (
            architecture,
            "target-lm-paired",
            "Source",
        ),
        f"{prefix}_target_lm_aspect_aspect_only_n4": (
            architecture,
            "target-lm-aspect",
            "No source",
        ),
        f"{prefix}_target_lm_aspect_aspect_source_n4": (
            architecture,
            "target-lm-aspect",
            "Source",
        ),
    }


RUNS = {
    **architecture_runs("lora_grid_retrained", "LoRA"),
    "loreft_target_lm_source_free_n4": ("LoReFT", "target-lm", "No source"),
    "loreft_target_lm_n4": ("LoReFT", "target-lm", "Source"),
    "loreft_core_target_lm_paired_source_free_n4": (
        "LoReFT",
        "target-lm-paired",
        "No source",
    ),
    "loreft_target_lm_paired_legacy_n4": ("LoReFT", "target-lm-paired", "Source"),
    "loreft_core_target_lm_aspect_aspect_only_n4": (
        "LoReFT",
        "target-lm-aspect",
        "No source",
    ),
    "loreft_core_target_lm_aspect_aspect_source_n4": (
        "LoReFT",
        "target-lm-aspect",
        "Source",
    ),
    **architecture_runs("soft_prompt_grid_retrained", "Soft Prompt Tuning"),
    "steering_core_target_lm_source_free_n4": (
        "Additive Steering",
        "target-lm",
        "No source",
    ),
    "steering_steer_target_lm": ("Additive Steering", "target-lm", "Source"),
    "steering_core_target_lm_paired_source_free_n4": (
        "Additive Steering",
        "target-lm-paired",
        "No source",
    ),
    "steering_steer_target_lm_paired": (
        "Additive Steering",
        "target-lm-paired",
        "Source",
    ),
    "steering_core_target_lm_aspect_aspect_only_n4": (
        "Additive Steering",
        "target-lm-aspect",
        "No source",
    ),
    "steering_core_target_lm_aspect_aspect_source_n4": (
        "Additive Steering",
        "target-lm-aspect",
        "Source",
    ),
    **architecture_runs("angular_steering_angular_grid", "Angular Steering"),
    **architecture_runs("residual_prompt_residual_grid", "Residual Prompt Tuning"),
    **architecture_runs("soft_prompt_spot_grid", "SPoT"),
}

BASELINES = [
    ("Identity", 1.000, 0.246),
    ("Shuffle control", 0.608, 0.414),
    ("Target sample", 0.732, 0.151),
]

COLORS = {
    "LoRA": "#1f77b4",
    "LoReFT": "#ff7f0e",
    "Soft Prompt Tuning": "#2ca02c",
    "Additive Steering": "#d62728",
    "Angular Steering": "#9467bd",
    "Residual Prompt Tuning": "#8c564b",
    "SPoT": "#17becf",
    "Baseline": "#4d4d4d",
}

MARKERS = {
    "target-lm": "o",
    "target-lm-paired": "s",
    "target-lm-aspect": "^",
}


def load_points() -> list[dict]:
    table = json.loads(REPORT.read_text(encoding="utf-8"))["table"]
    points = []
    for key, (architecture, variant, condition) in RUNS.items():
        row = table[key]
        points.append(
            {
                "architecture": architecture,
                "variant": variant,
                "condition": condition,
                "x": row["semantic.source_similarity"]["mean"],
                "y": row["trm.trm"]["mean"],
            }
        )
    points.extend(
        {
            "architecture": "Baseline",
            "variant": "baseline",
            "condition": "Baseline",
            "name": name,
            "x": source,
            "y": trm,
        }
        for name, source, trm in BASELINES
    )
    return points


def main() -> None:
    points = load_points()
    fig, ax = plt.subplots(figsize=(10, 12), dpi=180)
    fig.suptitle(
        "Source similarity vs. target-distribution match",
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

    offsets = {
        "Identity": (-48, 12),
        "Shuffle control": (10, 5),
        "Target sample": (-32, -20),
    }
    for point in points:
        if point["architecture"] != "Baseline":
            continue
        ax.annotate(
            point["name"],
            (point["x"], point["y"]),
            xytext=offsets[point["name"]],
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
        "Points are means; confidence intervals and the Pareto frontier line are not shown.",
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
