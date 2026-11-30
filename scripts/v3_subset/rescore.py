"""Rescore saved V3 outputs in the historical embedding space; no generation."""

import concurrent.futures
import hashlib
import json
import time

from run import DATA, PYTHON, ROOT, RUN, VARIANTS, call, environment


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    old_path = (
        ROOT / "runs/study3/report.heldout.extended-methods-embeddinggemma-300m-d512.json"
    )
    old = json.loads(old_path.read_text())
    expected = old["embedding_space"]
    assert expected == dict(
        backend="sentence-transformers",
        model="google/embeddinggemma-300m",
        dim=512,
        prompt="Clustering",
        slug="embeddinggemma-300m-d512",
    )
    jobs = [
        (arm, directory)
        for arm in ("linkedin_reddit", "four_platform")
        for directory in sorted((DATA / arm / "directions").iterdir())
    ]
    names = [f"loreft_{v}" for v in VARIANTS] + ["identity", "target_sample", "shuffle_control"]
    inputs = {
        str(RUN / arm / d.name / f"outputs.{n}.heldout.jsonl"): sha(
            RUN / arm / d.name / f"outputs.{n}.heldout.jsonl"
        )
        for arm, d in jobs
        for n in names
    }

    def worker(gpu, assigned):
        for arm, directory in assigned:
            print(f"Start GPU {gpu}: {arm}/{directory.name}", flush=True)
            command = [
                str(PYTHON),
                "-u",
                "-m",
                "transfer_eval.cli",
                "--data-dir",
                str(directory),
                "--run-dir",
                str(RUN / arm / directory.name),
                "evaluate",
                "--split",
                "heldout",
                "--fn",
                *names,
                "--metrics",
                "semantic",
                "trm",
                "degeneracy",
                "--embedding-backend",
                expected["backend"],
                "--embedding-model",
                expected["model"],
                "--embedding-dim",
                str(expected["dim"]),
                "--bootstrap-unit",
                "cell",
            ]
            call(
                command,
                environment(gpu),
                RUN / "logs" / f"rescore-d512-{arm}-{directory.name}.log",
            )
            report = json.loads(
                (
                    RUN / arm / directory.name / "report.heldout.embeddinggemma-300m-d512.json"
                ).read_text()
            )
            assert report["embedding_space"] == expected
            for key in ("embedding_prompt", "seed", "n_bootstrap", "bootstrap_unit"):
                assert report["config"]["eval"][key] == old["config"]["eval"][key]
            for name in names:
                for metric in ("semantic.source_similarity", "trm.trm"):
                    assert report["table"][name][metric]["n_cells"] == 12
            print(f"Finished: {arm}/{directory.name}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker, g, jobs[g::3]) for g in range(3)]
        for future in futures:
            future.result()
    for path, expected_hash in inputs.items():
        from pathlib import Path

        assert sha(Path(path)) == expected_hash
    for flags in ([], ["--no-ci"]):
        call(
            [
                str(PYTHON),
                str(ROOT / "scripts/v3_subset/plot.py"),
                "--embedding-dim",
                "512",
                *flags,
            ],
            environment(0),
            RUN / "logs/plot-d512.log",
        )
    result = {
        "status": "complete",
        "embedding_space": expected,
        "historical_report": str(old_path),
        "evaluations": len(jobs),
        "saved_output_hashes": inputs,
        "elapsed_seconds": time.monotonic() - started,
        "generation_performed": False,
    }
    (RUN / "rescore-d512.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"DONE: {len(jobs)} evaluations and both plot versions in {result['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
