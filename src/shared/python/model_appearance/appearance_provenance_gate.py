"""Provenance gate for a golfer appearance drop folder (UD #16432, slice 4).

Composes the intake validator (:mod:`gemini_drop`: appearance schema contract,
``MANIFEST.json`` sizes and SHA-256 pins) with two provenance checks the epic
requires: the manifest license must be on a clean-room allow-list, and the drop
must carry no historic photos, footage or reference images (those are local
visual reference only and are never committed).  The gate only reads the drop;
it never writes into it and never executes drop content.  Policy lives in
``src/config/golfer_appearance_provenance_16432.json``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.model_appearance.gemini_drop import (
    DropValidationError,
    validate_drop,
)

CONFIG_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "golfer_appearance_provenance_16432.json"
)
_CONFIG_LISTS = ("allowed_licenses", "forbidden_suffixes", "forbidden_name_tokens")


class ProvenanceGateError(ValueError):
    """A golfer drop failed the appearance provenance gate."""


@dataclass(frozen=True)
class GateConfig:
    """The serialized provenance policy."""

    issue: int
    allowed_licenses: frozenset[str]
    forbidden_suffixes: frozenset[str]
    forbidden_name_tokens: tuple[str, ...]


@dataclass(frozen=True)
class ProvenanceReport:
    """A drop that passed the gate."""

    golfer_slug: str
    license_id: str
    file_count: int


def load_gate_config(path: Path = CONFIG_PATH) -> GateConfig:
    """Load the policy; fail closed when it is missing, malformed or empty."""
    try:
        raw: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProvenanceGateError(f"gate config unreadable: {path}") from exc
    lists = {
        key: raw.get(key) if isinstance(raw, dict) else None for key in _CONFIG_LISTS
    }
    if not isinstance(raw, dict) or type(raw.get("issue")) is not int:
        raise ProvenanceGateError(f"gate config needs an integer issue: {path}")
    for key, value in lists.items():
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(v, str) for v in value)
        ):
            raise ProvenanceGateError(
                f"gate config {key} must be a non-empty string list"
            )
    return GateConfig(
        issue=raw["issue"],
        allowed_licenses=frozenset(lists["allowed_licenses"]),
        forbidden_suffixes=frozenset(lists["forbidden_suffixes"]),
        forbidden_name_tokens=tuple(lists["forbidden_name_tokens"]),
    )


def normalize_license(text: str) -> str:
    """Lower-case SPDX-style id: ``CC0 1.0 Universal`` -> ``cc0-1.0``."""
    lowered = re.sub(r"\s+universal$", "", str(text).strip().lower())
    return re.sub(r"[^a-z0-9.]+", "-", lowered).strip("-")


def _drop_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def _reject_reference_media(root: Path, config: GateConfig) -> None:
    for path in _drop_files(root):
        relative = path.relative_to(root).as_posix()
        name = relative.lower()
        if path.suffix.lower() in config.forbidden_suffixes or any(
            token in name for token in config.forbidden_name_tokens
        ):
            raise ProvenanceGateError(
                f"reference or historic media is not allowed: {relative}"
            )


def _reject_stray_images(root: Path, qc_preview: str) -> None:
    allowed = (root / qc_preview).resolve()
    for path in _drop_files(root):
        if path.suffix.lower() == ".png" and path.resolve() != allowed:
            relative = path.relative_to(root).as_posix()
            raise ProvenanceGateError(
                f"only the QC preview may be an image: {relative}"
            )


def check_drop_provenance(
    drop_dir: Path, *, config: GateConfig | None = None
) -> ProvenanceReport:
    """Gate one drop folder; return its report or raise :class:`ProvenanceGateError`."""
    root = Path(drop_dir).resolve()
    if not root.is_dir():
        raise ProvenanceGateError(f"drop is not a directory: {root}")
    policy = config or load_gate_config()
    _reject_reference_media(root, policy)
    try:
        drop = validate_drop(root, issue=policy.issue)
    except DropValidationError as exc:
        raise ProvenanceGateError(f"intake contract failed: {exc}") from exc
    _reject_stray_images(root, str(drop.appearance["qc_preview"]))
    license_id = normalize_license(drop.manifest["upstream_provenance"]["license"])
    if license_id not in policy.allowed_licenses:
        raise ProvenanceGateError(
            f"license {license_id!r} is not on the clean-room allow-list"
        )
    return ProvenanceReport(
        drop.golfer_slug, license_id, len(drop.manifest["files"]) + 1
    )
