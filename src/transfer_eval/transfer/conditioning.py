"""Inference prompt conditions shared by the trained local methods."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

from ..data.build_training import render_budgeted_prompt, render_prompt
from ..data.schema import TransferTask

ENV_MODE = "HARNESS_INFERENCE_MODE"
ENV_ASPECT_PROFILES = "HARNESS_ASPECT_PROFILE_FILE"
ENV_TRAIT_PROFILES = "HARNESS_TRAIT_PROFILE_FILE"
MODES = {
    "source", "source_free", "aspect", "aspect_source", "trait_source",
    "source_aspect", "source_aspect_text", "source_trait", "source_trait_text",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class InferenceConditioner:
    """Render one of the frozen inference prompt conditions.

    Target aspect profiles come only from a declared training JSONL. Source
    aspect modes instead require an annotation keyed by the task's source ID
    and source platform, including for unseen audiences. Missing annotations
    raise during rendering and must be recorded as failed outputs.
    """

    def __init__(
        self,
        mode: str | None = None,
        aspect_profile_file: str | os.PathLike | None = None,
        trait_profile_file: str | os.PathLike | None = None,
        seed: int = 17,
    ):
        self.mode = mode or os.environ.get(ENV_MODE, "source")
        if self.mode not in MODES:
            raise ValueError(f"{ENV_MODE} must be one of {sorted(MODES)}, got {self.mode!r}")
        raw_path = aspect_profile_file or os.environ.get(ENV_ASPECT_PROFILES)
        self.aspect_profile_file = Path(raw_path) if raw_path else None
        raw_traits = trait_profile_file or os.environ.get(ENV_TRAIT_PROFILES)
        self.trait_profile_file = Path(raw_traits) if raw_traits else None
        self.seed = int(seed)
        self.prompt_budget = int(os.environ.get("HARNESS_PROMPT_TOKEN_BUDGET", "0"))
        self._tokenizer = None
        self._profiles: dict[str, list[dict]] = {}
        self._profile_sha256: str | None = None
        self._source_db = None
        self._traits: dict[str, list[dict]] = {}
        if self.includes_aspects:
            self._load_profiles()
        if self.includes_traits:
            self._load_traits()

    @property
    def includes_source(self) -> bool:
        return self.mode in {"source", "aspect_source", "trait_source", "source_aspect_text", "source_trait_text"}

    @property
    def includes_aspects(self) -> bool:
        return self.mode in {"aspect", "aspect_source", "source_aspect", "source_aspect_text"}

    @property
    def includes_traits(self) -> bool:
        return self.mode in {"trait_source", "source_trait", "source_trait_text"}

    def _load_traits(self) -> None:
        if self.trait_profile_file is None:
            raise ValueError(f"{ENV_TRAIT_PROFILES} is required for mode={self.mode}")
        payload = json.loads(self.trait_profile_file.read_text(encoding="utf-8"))
        self._traits = payload.get("profiles", payload)
        if not self._traits:
            raise ValueError(f"{self.trait_profile_file} contains no trait profiles")

    def _trait_profile(self, task: TransferTask) -> list[dict] | None:
        if not self.includes_traits:
            return None
        platform = task.source_platform if self.mode.startswith("source_trait") else task.target_platform
        profile = self._traits.get(f"{task.room}::{platform}")
        if not self.mode.startswith("source_trait"):
            profile = profile or self._traits.get(task.room)
        if not profile:
            label = platform if self.mode.startswith("source_trait") else "target-platform"
            raise LookupError(f"no {label} trait profile for room {task.room}")
        return profile

    def _load_profiles(self) -> None:
        if self.aspect_profile_file is None:
            raise ValueError(f"{ENV_ASPECT_PROFILES} is required for mode={self.mode}")
        if not self.aspect_profile_file.exists():
            raise FileNotFoundError(self.aspect_profile_file)
        if self.mode.startswith("source_aspect"):
            if self.aspect_profile_file.suffix == ".sqlite3":
                self._source_db = sqlite3.connect(f"{self.aspect_profile_file.resolve().as_uri()}?mode=ro", uri=True)
                self._profile_sha256 = _sha256(self.aspect_profile_file)
                return
            payload = json.loads(self.aspect_profile_file.read_text(encoding="utf-8"))
            if payload.get("conditioning") != "source_post":
                raise ValueError("Source aspect file must declare conditioning=source_post")
            self._profiles = payload["profiles"]
            self._profile_sha256 = _sha256(self.aspect_profile_file)
            return
        grouped: dict[str, list[dict]] = defaultdict(list)
        with self.aspect_profile_file.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("split") != "train":
                    raise ValueError(
                        f"{self.aspect_profile_file} contains non-train record "
                        f"{record.get('post_id')}"
                    )
                if record.get("aspects"):
                    grouped[record["cell_id"]].append(record)
        if not grouped:
            raise ValueError(f"{self.aspect_profile_file} contains no aspect profiles")
        self._profiles = {
            cell_id: sorted(records, key=lambda record: record["post_id"])
            for cell_id, records in grouped.items()
        }
        self._profile_sha256 = _sha256(self.aspect_profile_file)

    def _profile(self, task: TransferTask) -> dict | None:
        if not self.includes_aspects:
            return None
        if self.mode.startswith("source_aspect"):
            if self._source_db is not None:
                row = self._source_db.execute("SELECT post_id, platform, aspects FROM posts WHERE post_id=?", (task.source_post_id,)).fetchone()
                if row is None or row[1] != task.source_platform or row[2] is None:
                    raise LookupError(f"no source-post aspect annotation for {task.source_post_id}")
                return {"post_id": row[0], "platform": row[1], "split": task.split, "aspects": json.loads(row[2])}
            profile = self._profiles.get(task.source_post_id)
            if not profile or profile.get("platform") != task.source_platform:
                raise LookupError(f"no source-post aspect annotation for {task.source_post_id}")
            if profile.get("post_id") != task.source_post_id:
                raise ValueError("Source aspect annotation ID mismatch")
            return profile
        choices = self._profiles.get(task.cell_id, [])
        if not choices:
            raise LookupError(f"no train-split aspect profile for cell {task.cell_id}")
        digest = hashlib.blake2b(
            f"{self.seed}:{task.task_id}".encode(), digest_size=8
        ).digest()
        return choices[int.from_bytes(digest, "big") % len(choices)]

    def render(self, task: TransferTask, source_text: str | None = None) -> str:
        profile = self._profile(task)
        if source_text is None and self.includes_source:
            source_text = task.source_text
        kwargs = dict(
            room=task.room,
            topic=task.topic,
            domain=task.domain,
            target_platform=task.target_platform,
            source_text=source_text if self.includes_source else None,
            source_platform=task.source_platform,
            aspects=profile["aspects"] if profile else None,
            traits=self._trait_profile(task),
            attribute_origin="source" if self.mode.startswith(("source_trait", "source_aspect")) else "target",
        )
        if self.prompt_budget:
            if self._tokenizer is None:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
            return render_budgeted_prompt(self._tokenizer, self.prompt_budget, **kwargs)
        return render_prompt(**kwargs)

    def task_metadata(self, task: TransferTask) -> dict:
        metadata = {
            "inference_mode": self.mode,
            "source_post_in_prompt": self.includes_source,
            "aspects_in_prompt": self.includes_aspects,
            "traits_in_prompt": self.includes_traits,
            "attribute_origin": "source" if self.mode.startswith("source_") and (self.includes_traits or self.includes_aspects) else "target",
        }
        if self.includes_aspects:
            try:
                profile = self._profile(task)
            except (LookupError, ValueError, KeyError, sqlite3.Error) as exc:
                metadata["aspect_profile_missing"] = True
                metadata["aspect_profile_error"] = str(exc)
            else:
                metadata.update(
                    {
                        "aspect_profile_missing": False,
                        "aspect_profile_post_id": profile["post_id"],
                        "aspect_profile_split": profile["split"],
                        "aspects": profile["aspects"],
                    }
                )
        return metadata

    def describe(self) -> dict:
        return {
            "inference_mode": self.mode,
            "source_post_in_prompt": self.includes_source,
            "aspects_in_prompt": self.includes_aspects,
            "aspect_profile_file": (
                str(self.aspect_profile_file) if self.aspect_profile_file else None
            ),
            "aspect_profile_sha256": self._profile_sha256,
            "aspect_profile_policy": (
                "source-post annotation by source_post_id"
                if self.mode.startswith("source_aspect")
                else "deterministic same-cell train-split profile by task_id"
                if self.includes_aspects
                else None
            ),
            "aspect_profile_cells": None if self._source_db is not None else len(self._profiles),
            "trait_profile_file": str(self.trait_profile_file) if self.trait_profile_file else None,
            "trait_profile_rooms": len(self._traits),
            "trait_profile_sha256": _sha256(self.trait_profile_file) if self.trait_profile_file else None,
            "prompt_token_budget": self.prompt_budget or None,
            "source_text_policy": "prefix tokens within budget; preserve other fields" if self.prompt_budget else "complete",
        }
