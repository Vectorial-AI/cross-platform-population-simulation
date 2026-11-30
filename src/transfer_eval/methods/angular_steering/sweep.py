"""Select the Angular Steering angle and adaptive mask on development data.

The fitted plane does not determine an intervention angle.  This sweep compares
candidate angles with an unsteered generation from the identical model and
random seed.  A candidate is eligible only when it is non-inferior on both
target-centroid similarity and source similarity, and stays below the configured
degeneracy ceiling.  Heldout tasks and references are never read here.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "cluster"))

from transfer_eval.config import DEFAULT_DATA_DIR  # noqa: E402
from transfer_eval.data.build_training import render_prompt  # noqa: E402
from transfer_eval.methods.angular_steering.generate import (  # noqa: E402
    AngularGenerator,
)
from transfer_eval.methods.angular_steering.runtime import (  # noqa: E402
    AngularSpec,
    load_artifact,
)
from transfer_eval.methods.steering.generate import (  # noqa: E402
    GenConfig,
    SteeredGenerator,
)
from transfer_eval.methods.steering.sweep_steering import (  # noqa: E402
    Embedder,
    dev_reference_texts,
    dev_tasks,
    reference_ceiling,
    score_pool,
    selection_source,
)

log = logging.getLogger("sweep_angular_steering")


def select_pareto_point(
    results: list[dict], max_degeneracy: float
) -> tuple[dict | None, dict | None, list[dict]]:
    """Select a non-inferior intervention relative to the unsteered baseline."""
    baseline = next((result for result in results if result.get("baseline")), None)
    eligible = []
    if baseline:
        eligible = [
            result
            for result in results
            if not result.get("baseline")
            and result["degeneracy"] <= max_degeneracy
            and result["centroid_cos"] == result["centroid_cos"]
            and result["source_cos"] == result["source_cos"]
            and result["centroid_cos"] >= baseline["centroid_cos"]
            and result["source_cos"] >= baseline["source_cos"]
        ]
    chosen = (
        max(
            eligible,
            key=lambda result: (
                result["centroid_cos"] - baseline["centroid_cos"],
                result["source_cos"] - baseline["source_cos"],
            ),
        )
        if eligible
        else None
    )
    return chosen, baseline, eligible


def _unsteered_generate(gen: AngularGenerator, items: list[dict], draw: int) -> list[dict]:
    """Generate without hooks while reusing the already-loaded angular model."""
    results = []
    for start in range(0, len(items), gen.cfg.batch_size):
        chunk = items[start : start + gen.cfg.batch_size]
        try:
            texts = SteeredGenerator._generate_batch(  # noqa: SLF001
                gen, [item["prompt"] for item in chunk], draw, {}
            )
            results.extend(
                {
                    "text": text,
                    "ok": bool(text.strip()),
                    "error": None if text.strip() else "empty_generation",
                }
                for text in texts
            )
        except Exception as exc:  # noqa: BLE001 - failures remain in the pool
            results.extend(
                {
                    "text": "",
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                for _item in chunk
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--angles", default="90,120,150,180,210,240,270")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--max-degeneracy", type=float, default=0.15)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ckpt-dir", default=os.environ.get("HARNESS_CKPT_DIR", ""))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    from checkpointing import resume_or_start, save_checkpoint

    artifact = load_artifact(args.artifact)
    root = Path(__file__).resolve().parents[4]
    out = args.out or args.artifact.parent / f"sweep.{args.artifact.stem}.json"
    ckpt_dir = args.ckpt_dir or str(
        root / "runs" / "checkpoints" / f"sweep_{args.artifact.stem}"
    )
    tasks = dev_tasks(args.data_dir, args.limit)
    references = dev_reference_texts(args.data_dir)
    items = [
        {
            "task_id": task.task_id,
            "cell_id": task.cell_id,
            "source": task.source_text,
            "prompt": render_prompt(
                room=task.room,
                topic=task.topic,
                domain=task.domain,
                target_platform=task.target_platform,
                source_text=task.source_text,
                source_platform=task.source_platform,
            ),
        }
        for task in tasks
    ]
    angles = [float(value) % 360.0 for value in args.angles.split(",") if value.strip()]
    if not angles:
        raise ValueError("--angles must contain at least one angle")
    grid = [{"baseline": True, "angle_degrees": None, "adaptive": None}]
    grid.extend(
        {"baseline": False, "angle_degrees": angle, "adaptive": adaptive}
        for adaptive in (True, False)
        for angle in angles
    )

    gen = AngularGenerator(
        artifact,
        GenConfig(
            model_id=artifact["base_model"],
            load_in_4bit=True,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            batch_size=args.batch_size,
            seed=17,
            initial_adapter=artifact.get("initial_adapter"),
        ),
    )
    gen.load()
    embedder = Embedder(device=args.embedding_device)
    reference_matrix = embedder.encode(references)
    ceiling = reference_ceiling(embedder, reference_matrix)
    results: list[dict] = []

    def restore(checkpoint):
        results.extend(checkpoint.payload["results"])

    start_step, _ = resume_or_start(ckpt_dir, restore=restore)
    log.info(
        "start_step=%d of %d grid points; dev tasks=%d references=%d",
        start_step,
        len(grid),
        len(tasks),
        len(references),
    )
    started = time.time()
    for step in range(start_step, len(grid)):
        point = grid[step]
        if point["baseline"]:
            outputs = _unsteered_generate(gen, items, draw=0)
        else:
            outputs = gen.generate(
                items,
                AngularSpec(
                    angle_degrees=point["angle_degrees"],
                    adaptive=point["adaptive"],
                ),
                draw=0,
            )
        texts = [output["text"] for output in outputs]
        scored = score_pool(
            embedder,
            texts,
            [item["source"] for item in items],
            references,
            reference_matrix,
        )
        record = {
            **point,
            **scored,
            "n_failed": sum(not output["ok"] for output in outputs),
            "example": next((text for text in texts if text.strip()), ""),
        }
        results.append(record)
        save_checkpoint(
            ckpt_dir,
            step + 1,
            payload={"results": results},
            meta={"grid_point": point},
            keep_last=2,
        )
        log.info(
            "grid %d/%d angle=%s adaptive=%s centroid=%s source=%s degeneracy=%s (%.0fs)",
            step + 1,
            len(grid),
            point["angle_degrees"],
            point["adaptive"],
            scored["centroid_cos"],
            scored["source_cos"],
            scored["degeneracy"],
            time.time() - started,
        )

    chosen, baseline, eligible = select_pareto_point(results, args.max_degeneracy)
    payload = {
        "artifact": {
            "path": str(args.artifact),
            "sha256": artifact["sha256"],
            "variant": artifact["variant"],
            "base_model": artifact["base_model"],
            "counts": artifact["counts"],
        },
        "sweep": {
            "split": selection_source(args.data_dir),
            "n_dev_tasks": len(tasks),
            "n_dev_cells": len({task.cell_id for task in tasks}),
            "n_reference_posts": len(references),
            "embedding_backend": embedder.backend,
            "embedding_device": args.embedding_device,
            "angles": angles,
            "adaptive_values": [True, False],
            "max_degeneracy": args.max_degeneracy,
            "objective": (
                "Pareto non-inferior centroid_cos and source_cos versus unsteered, "
                "subject to the degeneracy ceiling"
            ),
            "generation": gen.cfg.to_dict(),
        },
        "reference_ceiling": ceiling,
        "baseline_unsteered": baseline,
        "chosen": chosen,
        "eligible": eligible,
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chosen_path = args.artifact.parent / f"chosen.angular_steering.{artifact['variant']}.json"
    if chosen:
        chosen_path.write_text(
            json.dumps(
                {
                    "angle_degrees": chosen["angle_degrees"],
                    "adaptive": chosen["adaptive"],
                    "selected_on": selection_source(args.data_dir),
                    "objective": payload["sweep"]["objective"],
                    "dev": {
                        key: chosen[key]
                        for key in ("centroid_cos", "energy_dist", "source_cos", "degeneracy")
                    },
                    "baseline_unsteered": {
                        key: baseline[key]
                        for key in ("centroid_cos", "energy_dist", "source_cos", "degeneracy")
                    },
                    "reference_ceiling": ceiling,
                    "sweep_file": str(out),
                    "artifact_sha256": artifact["sha256"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info(
            "selected angle=%s adaptive=%s -> %s",
            chosen["angle_degrees"],
            chosen["adaptive"],
            chosen_path,
        )
    else:
        log.warning("no angular point was non-inferior to the unsteered baseline")
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
