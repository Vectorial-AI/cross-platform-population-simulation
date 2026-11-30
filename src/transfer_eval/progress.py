"""Optional structured progress events; never part of measurement outputs."""
from __future__ import annotations

import json
import os

PREFIX = "@@HARNESS_PROGRESS@@"


def emit_progress(phase: str, completed: int | None = None, total: int | None = None,
                  unit: str = "items", **details) -> None:
    if os.environ.get("HARNESS_PROGRESS") != "1":
        return
    print(PREFIX + json.dumps(dict(phase=phase, completed=completed, total=total,
                                  unit=unit, **details), sort_keys=True), flush=True)
