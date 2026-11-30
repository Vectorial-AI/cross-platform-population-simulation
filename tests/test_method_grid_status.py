"""Status estimates must distinguish training from total job completion."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "grid_status", Path(__file__).resolve().parents[1] / "scripts/v4_subset/status_page.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_generation_counts_both_source_conditions():
    assert module.progress(
        "lora_target_lm_with_source 384/384\nlora_target_lm_without_source 32/384\n"
    ) == ("Generating · both source conditions", 416, 768)


def test_training_eta_is_not_full_job_eta(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "status.json").write_text(
        json.dumps(
            {
                "state": "running",
                "jobs": {"lora.target_lm": {"state": "running", "started_at": 1}},
            }
        )
    )
    (tmp_path / "logs/lora.target_lm.log").write_text(
        "23:59:50 INFO epoch 1 step 20/100\n00:00:10 INFO epoch 1 step 40/100\n"
    )
    row = module.Monitor(tmp_path).snapshot()["jobs"][0]
    assert row["stage_eta"] == 60
    assert row["job_eta"] is None


def test_failure_has_no_finish_estimate(tmp_path):
    (tmp_path / "status.json").write_text(
        json.dumps(
            {
                "state": "failed",
                "jobs": {"lora.target_lm": {"state": "failed", "started_at": 1, "ended_at": 2}},
            }
        )
    )
    row = module.Monitor(tmp_path).snapshot()["jobs"][0]
    assert row["job_eta"] is None
    assert row["phase"] == "Failed"
