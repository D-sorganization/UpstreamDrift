"""Contract gate for the Model Explorer demo bundle (#15648, plan item 4).

The committed demo swing the explorer offers must sit on the current golfer
model: not listed in ``src/config/golfer_model_legacy_assets.json``, its
embedded spec (JSON bytes under ``spec``, as ``same_input.bundle`` writes it)
resolving to no part ``golfer_model_versions.json`` deprecates, and carrying
finite, non-zero ``efforts``. :func:`resolve_bundle_with_legacy_fallback`
lets the explorer keep offering a legacy bundle during the migration, but
only with a ``DeprecationWarning`` that names it.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.contracts import PostconditionError, PreconditionError
from src.shared.python.model_appearance.golfer_model_versions import deprecated_parts

MIN_NONZERO_EFFORT_ABS = 1e-6
_EFFORTS_KEY = "efforts"
_SPEC_KEY = "spec"


def _require(condition: bool, message: str, value: Any = None) -> None:
    """Precondition that holds under ``python -O`` (``PreconditionError``)."""
    if not condition:
        raise PreconditionError(message, value)


def _ensure(condition: bool, message: str, value: Any = None) -> None:
    """Postcondition that holds under ``python -O`` (``PostconditionError``)."""
    if not condition:
        raise PostconditionError(message, value)


@dataclass(frozen=True)
class DemoBundleAudit:
    """What :func:`audit_demo_bundle` proved about one bundle."""

    bundle_rel_path: str
    hand_visual_backend: str
    body_visual_backend: str
    max_abs_effort: float


@dataclass(frozen=True)
class FallbackResolution:
    """The bundle to open and whether it is the legacy fallback."""

    bundle_path: Path
    used_legacy_fallback: bool
    reason: str


def load_legacy_bundle_set(legacy_assets_path: Path) -> frozenset[str]:
    """Repo-relative POSIX paths of every committed legacy bundle."""
    _require(legacy_assets_path.is_file(), "legacy assets file must exist")
    document = json.loads(legacy_assets_path.read_text(encoding="utf-8"))
    entries = document.get("legacy_bundles") if isinstance(document, dict) else None
    _require(
        isinstance(entries, list)
        and all(isinstance(item, str) and item for item in entries),
        "legacy_bundles must be a list of non-empty strings",
        entries,
    )
    return frozenset(entries)  # type: ignore[arg-type]


def _rel_posix(bundle_path: Path, repo_root: Path) -> str:
    resolved, root = bundle_path.resolve(), repo_root.resolve()
    _require(
        resolved.is_relative_to(root),
        f"bundle must lie inside repo_root {root}",
        str(resolved),
    )
    return resolved.relative_to(root).as_posix()


def _read_bundle(bundle_path: Path) -> tuple[Mapping[str, Any], np.ndarray]:
    with np.load(bundle_path, allow_pickle=False) as data:
        _require(_SPEC_KEY in data.files, "bundle must embed a spec", data.files)
        _require(_EFFORTS_KEY in data.files, "bundle must carry efforts", data.files)
        spec = json.loads(data[_SPEC_KEY].tobytes())
        raw_efforts = data[_EFFORTS_KEY]
        _require(
            raw_efforts.dtype.kind in "iuf",
            "efforts must be a real numeric array",
            raw_efforts.dtype.name,
        )
        efforts = np.asarray(raw_efforts, dtype=np.float64)
    _require(isinstance(spec, dict), "embedded spec must be a JSON object")
    return spec, efforts


def _subject_selectors(spec: Mapping[str, Any]) -> tuple[str, str]:
    """``(hand, body)`` visual backend selectors, validated as non-empty strings."""
    _require(
        "subject" in spec and isinstance(spec["subject"], Mapping),
        "embedded spec must carry a subject mapping",
        spec.get("subject"),
    )
    subject: Mapping[str, Any] = spec["subject"]
    hand = subject.get("hand_visual_backend")
    body = subject.get("body_visual_backend")
    _require(
        isinstance(hand, str) and bool(hand),
        "subject.hand_visual_backend must be a non-empty string",
        hand,
    )
    _require(
        isinstance(body, str) and bool(body),
        "subject.body_visual_backend must be a non-empty string",
        body,
    )
    return str(hand), str(body)


def _max_abs_effort(efforts: np.ndarray, min_effort_abs: float) -> float:
    _require(efforts.size > 0, "efforts must be non-empty", efforts.shape)
    _require(bool(np.all(np.isfinite(efforts))), "efforts must all be finite")
    peak = float(np.max(np.abs(efforts)))
    _require(peak > min_effort_abs, "efforts must not be all zero", peak)
    return peak


def audit_demo_bundle(
    bundle_path: Path,
    repo_root: Path,
    legacy_assets_path: Path,
    *,
    min_effort_abs: float = MIN_NONZERO_EFFORT_ABS,
) -> DemoBundleAudit:
    """Prove ``bundle_path`` is a current-model bundle with real efforts.

    Preconditions (``ValueError`` on violation): the file exists inside
    ``repo_root``, is not in ``legacy_bundles``, embeds a spec with non-empty
    string subject selectors resolving to no deprecated golfer part, and has
    finite efforts peaking above ``min_effort_abs``. Postcondition:
    ``max_abs_effort > min_effort_abs``.
    """
    _require(
        isinstance(min_effort_abs, (int, float))
        and not isinstance(min_effort_abs, bool)
        and bool(np.isfinite(min_effort_abs))
        and min_effort_abs > 0.0,
        "min_effort_abs must be a finite positive number",
        min_effort_abs,
    )
    _require(bundle_path.is_file(), "bundle file must exist", str(bundle_path))
    rel = _rel_posix(bundle_path, repo_root)
    _require(
        rel not in load_legacy_bundle_set(legacy_assets_path),
        "bundle is listed in legacy_bundles; migrate it to the current model",
        rel,
    )
    spec, efforts = _read_bundle(bundle_path)
    stale = [f"{item.field}={item.value}" for item in deprecated_parts(spec)]
    _require(not stale, f"bundle spec uses deprecated golfer parts {stale}", rel)
    peak = _max_abs_effort(efforts, min_effort_abs)
    hand, body = _subject_selectors(spec)
    audit = DemoBundleAudit(
        bundle_rel_path=rel,
        hand_visual_backend=hand,
        body_visual_backend=body,
        max_abs_effort=peak,
    )
    _ensure(audit.max_abs_effort > min_effort_abs, "audited peak effort", peak)
    return audit


def _primary_failure(
    primary_path: Path, repo_root: Path, legacy_assets_path: Path
) -> str | None:
    """Why ``primary_path`` cannot be used, or ``None`` when it passes."""
    if not primary_path.is_file():
        return f"primary bundle missing: {primary_path}"
    try:
        audit_demo_bundle(primary_path, repo_root, legacy_assets_path)
    except ValueError as exc:
        return f"primary bundle failed the contract: {exc}"
    return None


def resolve_bundle_with_legacy_fallback(
    primary_path: Path,
    fallback_path: Path | None,
    *,
    repo_root: Path,
    legacy_assets_path: Path,
) -> FallbackResolution:
    """``primary_path`` when it passes :func:`audit_demo_bundle`, else the
    existing ``fallback_path`` with a ``DeprecationWarning``.

    Raises ``ValueError`` when neither is usable. Postcondition: the returned
    ``bundle_path`` is an existing file.
    """
    failure = _primary_failure(primary_path, repo_root, legacy_assets_path)
    if failure is None:
        resolution = FallbackResolution(primary_path.resolve(), False, "current")
    else:
        if fallback_path is None or not fallback_path.is_file():
            raise ValueError(f"no usable demo bundle ({failure}), no fallback")
        warnings.warn(
            f"Using legacy golfer demo bundle {fallback_path.name} ({failure}); "
            "see #15648",
            DeprecationWarning,
            stacklevel=2,
        )
        resolution = FallbackResolution(fallback_path.resolve(), True, failure)
    _ensure(resolution.bundle_path.is_file(), "resolved bundle must exist")
    return resolution
