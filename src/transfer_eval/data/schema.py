"""Typed records exchanged by dataset, transfer, and evaluation stages."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PostRecord(BaseModel):
    post_id: str
    cell_id: str
    room: str
    room_raw: str | None = None
    topic: str
    platform: str
    domain: str
    text: str
    post_type: str | None = None
    post_date: str | None = None
    url: str | None = None
    source: str | None = None
    subreddit: str | None = None
    job_title: str | None = None
    n_chars: int | None = None
    split: str
    legacy_labels: dict[str, Any] = Field(default_factory=dict)


class CellRecord(BaseModel):
    cell_id: str
    room: str
    topic: str
    tier: str
    heldout_cell: bool
    n_linkedin: int
    n_reddit: int
    post_ids: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    domains: list[str] = Field(default_factory=list)


class TransferTask(BaseModel):
    task_id: str
    cell_id: str
    room: str
    topic: str
    domain: str
    split: str
    source_platform: str
    target_platform: str
    source_post_id: str
    source_text: str
    target_reference_ids: list[str] = Field(default_factory=list)
    exemplar_ids: list[str] = Field(default_factory=list)
    heldout_cell: bool = False


class TransferOutput(BaseModel):
    task_id: str
    cell_id: str
    transfer_fn: str
    output_text: str
    meta: dict[str, Any] = Field(default_factory=dict)
