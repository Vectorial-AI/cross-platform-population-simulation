"""Validate all direction/embedding paths using existing-post baselines only."""

import json

from run import DATA, PYTHON, RUN, call, environment


def main():
    env = environment(1)
    summary = {}
    for arm in ("linkedin_reddit", "four_platform"):
        for directory in sorted((DATA / arm / "directions").iterdir()):
            destination = RUN / "preflight-evaluation" / arm / directory.name
            log = RUN / "logs" / f"preflight-{arm}-{directory.name}.log"
            common = [
                str(PYTHON),
                "-u",
                "-m",
                "transfer_eval.cli",
                "--data-dir",
                str(directory),
                "--run-dir",
                str(destination),
            ]
            call(
                common
                + [
                    "transfer",
                    "--fn",
                    "identity",
                    "target_sample",
                    "shuffle_control",
                    "--split",
                    "heldout",
                    "--n-samples",
                    "4",
                ],
                env,
                log,
            )
            call(
                common
                + [
                    "evaluate",
                    "--split",
                    "heldout",
                    "--fn",
                    "identity",
                    "target_sample",
                    "shuffle_control",
                    "--metrics",
                    "semantic",
                    "trm",
                    "degeneracy",
                    "--embedding-backend",
                    "sentence-transformers",
                    "--embedding-model",
                    "google/embeddinggemma-300m",
                    "--embedding-dim",
                    "256",
                    "--bootstrap-unit",
                    "cell",
                ],
                env,
                log,
            )
            report = json.loads(
                (destination / "report.heldout.embeddinggemma-300m-d256.json").read_text()
            )
            for name in ("identity", "target_sample", "shuffle_control"):
                assert report["table"][name]["trm.trm"]["n_cells"] == 12
            target = report["table"]["target_sample"]["trm.trm"]
            shuffle = report["table"]["shuffle_control"]["trm.trm"]
            summary[f"{arm}/{directory.name}"] = {
                "n_cells": 12,
                "target_trm": target,
                "shuffle_trm": shuffle,
                "target_shuffle_intervals_separate": target["ci_high"] < shuffle["ci_low"],
            }
            print(
                directory.name,
                summary[f"{arm}/{directory.name}"]["target_shuffle_intervals_separate"],
                flush=True,
            )
    (RUN / "baseline-preflight.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
