"""Inference-only V4 context: exact source annotations and LinkedIn profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..data.v4 import STYLES, VARIANTS, render_v4


class V4Conditioner:
    def __init__(self, path, variant, style):
        if variant not in VARIANTS or style not in STYLES:
            raise ValueError("V4 requires an explicit training variant and inference style")
        self.path = Path(path)
        self.variant, self.style = variant, style
        self.payload = json.loads(self.path.read_text())
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if self.payload["schema"] != "v4-source-context-1":
            raise ValueError("Unsupported V4 source context")

    @property
    def includes_source(self):
        return self.style == "with_source"

    @property
    def includes_aspects(self):
        return self.variant == "target_lm_aspect"

    @property
    def includes_traits(self):
        return self.variant == "target_lm_trait"

    def render(self, task):
        source = self.payload["sources"][task.source_post_id]
        if (
            task.source_platform != "linkedin"
            or task.target_platform != "reddit"
            or source["room"] != task.room
            or source["topic"] != task.topic
            or source["domain"] != task.domain
            or source["text_sha256"] != hashlib.sha256(task.source_text.encode()).hexdigest()
        ):
            raise ValueError("Task does not match its frozen V4 source context")
        return render_v4(
            audience=source["audience"],
            domain=task.domain,
            topic=task.topic,
            variant=self.variant,
            source_text=task.source_text if self.includes_source else None,
            source_aspects=source["aspects"] if self.includes_aspects else None,
            source_profile=self.payload["linkedin_profiles"][task.room]
            if self.includes_traits
            else None,
        )

    def task_metadata(self, task):
        return dict(
            inference_mode=self.style,
            training_variant=self.variant,
            source_post_in_prompt=self.includes_source,
            aspects_in_prompt=self.includes_aspects,
            traits_in_prompt=self.includes_traits,
            aspect_source_post_id=task.source_post_id if self.includes_aspects else None,
            target_annotations_in_prompt=False,
            trait_platform="linkedin" if self.includes_traits else None,
            source_context_sha256=self.sha256,
        )

    def describe(self):
        return dict(
            v4=True,
            inference_mode=self.style,
            training_variant=self.variant,
            source_context_file=str(self.path),
            source_context_sha256=self.sha256,
            source_post_in_prompt=self.includes_source,
            aspects_in_prompt=self.includes_aspects,
            traits_in_prompt=self.includes_traits,
        )
