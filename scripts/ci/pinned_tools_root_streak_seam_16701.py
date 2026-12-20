"""Pure seam for pinned Tools roots and scheduled streaks (#16701).

No environment reads, no I/O beyond existence checks, explicit guards only
(never ``assert``) so contracts hold under ``python -O``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "PinnedRootsResolution",
    "PinnedToolsRootMissingError",
    "SeamContractError",
    "StreakGateDecision",
    "evaluate_scheduled_streak_gate",
    "resolve_pinned_tools_roots",
]

_DIRS = ("shared", "sidekick", "chat", "python/src/utils")
_FILES = ("contracts.py",)
_TRUTHY = {"1", "true", "yes", "on"}
_FAILURES = {"failure", "timed_out", "startup_failure"}
_NEUTRAL = {"cancelled", "skipped", "neutral"}
_HELD = "package-standalone-sidekick"


class SeamContractError(ValueError):
    """Caller input breached a seam guard."""


class PinnedToolsRootMissingError(RuntimeError):
    """Strict release/CI mode requires pinned Tools roots that are absent."""


@dataclass(frozen=True)
class PinnedRootsResolution:
    strict_required: bool
    canonical_src_posix: str
    force_include: Mapping[str, str]
    missing_rel_paths: tuple[str, ...]


@dataclass(frozen=True)
class StreakGateDecision:
    streak: int
    should_alert: bool
    dedup_key: str
    failing_run_ids: tuple[int, ...]


def _rel(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str")
    bad = (
        not value.strip()
        or "\x00" in value
        or "\\" in value
        or value.startswith("/")
        or ":" in value.split("/", 1)[0]
        or ".." in value.split("/")
        or _HELD in value
        or value.endswith(".spec")
    )
    parts = [p for p in value.split("/") if p not in ("", ".")]
    if bad or not parts:
        raise SeamContractError("PATH_TRAVERSAL_OR_HELD_SURFACE")
    return "/".join(parts)


def _int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("BOOL_OR_NON_INT_STREAK")
    if value < minimum:
        raise SeamContractError(f"{name} below minimum {minimum}")
    return value


def _entries(cfg: object) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not isinstance(cfg, Mapping):
        raise TypeError("build_config must be a Mapping")
    out: list[tuple[str, ...]] = []
    for key, defaults in (("required_dirs", _DIRS), ("required_files", _FILES)):
        raw = cfg.get(key, defaults)
        if not isinstance(raw, tuple):
            raise TypeError(f"{key} must be a tuple[str, ...]")
        if not raw:
            raise SeamContractError("EMPTY_BUILD_ENV_OR_VERSION")
        for entry in raw:
            _rel(entry, key)
        out.append(tuple(raw))
    return out[0], out[1]


def _no_symlink(project_root: Path, rel_posix: str) -> None:
    cursor = project_root
    for part in rel_posix.split("/"):
        cursor = cursor / part
        if cursor.is_symlink():
            raise SeamContractError("PATH_TRAVERSAL_OR_HELD_SURFACE")
        if not cursor.exists():
            break


def resolve_pinned_tools_roots(
    *,
    project_root: Path,
    artifact_rel_root: str,
    version: str,
    build_env: Mapping[str, str],
    build_config: Mapping[str, object],
    require_artifact_dir: bool = False,
) -> PinnedRootsResolution:
    """Fail closed on missing pinned roots when version != editable or CI truthy."""
    if not isinstance(require_artifact_dir, bool):
        raise TypeError("require_artifact_dir must be bool")
    if not isinstance(project_root, Path):
        raise TypeError("project_root must be a Path")
    if project_root.is_symlink():
        raise SeamContractError("PATH_TRAVERSAL_OR_HELD_SURFACE")
    if not project_root.is_dir():
        raise FileNotFoundError(
            f"project_root is not an existing directory: {project_root}"
        )
    if not isinstance(version, str) or not version.strip():
        raise SeamContractError("EMPTY_BUILD_ENV_OR_VERSION")
    if not isinstance(build_env, Mapping):
        raise TypeError("build_env must be a Mapping[str, str]")
    for key, value in build_env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("build_env must map str to str")
    if "CI" in build_env and not build_env["CI"].strip():
        raise SeamContractError("EMPTY_BUILD_ENV_OR_VERSION")
    dirs, files = _entries(build_config)
    src_posix = _rel(artifact_rel_root, "artifact_rel_root")
    src = project_root / src_posix
    if not src.resolve().is_relative_to(project_root.resolve()):
        raise SeamContractError("PATH_TRAVERSAL_OR_HELD_SURFACE")
    strict = version != "editable" or build_env.get("CI", "").strip().lower() in _TRUTHY
    if require_artifact_dir and not src.is_dir():
        raise PinnedToolsRootMissingError(
            "Pinned Tools package roots are required for release/CI builds; "
            f"searched directory {src_posix} under {project_root}; "
            "run git submodule update --init --depth 1 vendor/ud-tools"
        )
    missing: list[str] = []
    force: dict[str, str] = {}
    for rel_dir in dirs:
        _no_symlink(project_root, f"{src_posix}/{rel_dir}")
        target = src / rel_dir
        if not target.is_dir():
            missing.append(rel_dir)
            continue
        dest = rel_dir.rsplit("/", 1)[-1]
        for path in sorted(target.rglob("*")):
            if path.is_file() and not path.is_symlink():
                rel = path.relative_to(target).as_posix()
                force[f"{src_posix}/{rel_dir}/{rel}"] = f"{dest}/{rel}"
    for rel_file in files:
        _no_symlink(project_root, f"{src_posix}/{rel_file}")
        if (src / rel_file).is_file():
            force[f"{src_posix}/{rel_file}"] = rel_file.rsplit("/", 1)[-1]
        else:
            missing.append(rel_file)
    missing_t = tuple(sorted(missing))
    if strict and missing_t:
        raise PinnedToolsRootMissingError(
            "Pinned Tools package roots are required for release/CI builds; "
            f"missing: {', '.join(missing_t)} under {src_posix}; "
            "run git submodule update --init --depth 1 vendor/ud-tools"
        )
    return PinnedRootsResolution(
        strict, src_posix, {} if missing_t else force, missing_t
    )


def evaluate_scheduled_streak_gate(
    runs: Any,
    *,
    threshold: int = 2,
    prior_streak: int = 0,
    seen_incident_keys: Any = frozenset(),
) -> StreakGateDecision:
    """Count leading consecutive scheduled failures; alert once at threshold.

    Neutral/non-terminal runs neither extend nor reset the streak. A positive
    ``prior_streak`` (from an earlier window) extends it only while the newest
    verdicts are failures.
    """
    threshold = _int("threshold", threshold, 2)
    prior_streak = _int("prior_streak", prior_streak, 0)
    if not isinstance(seen_incident_keys, (frozenset, set)):
        raise TypeError("seen_incident_keys must be a frozenset[str]")
    if any(not isinstance(k, str) for k in seen_incident_keys):
        raise TypeError("seen_incident_keys must contain str")
    if isinstance(runs, (str, bytes)) or not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list of run records")
    clean: list[dict[str, Any]] = []
    for record in runs:
        if not isinstance(record, Mapping) or any(
            f not in record
            for f in (
                "run_id",
                "workflow_file",
                "event",
                "status",
                "conclusion",
                "created_at_utc",
            )
        ):
            raise SeamContractError("INVALID_RUN_RECORD")
        workflow = record["workflow_file"]
        if not isinstance(workflow, str) or not workflow.strip():
            raise SeamContractError("INVALID_RUN_RECORD")
        if _HELD in workflow or workflow.endswith(".spec"):
            raise SeamContractError("PATH_TRAVERSAL_OR_HELD_SURFACE")
        if any(
            not isinstance(record[f], str) or not record[f].strip()
            for f in ("event", "status", "created_at_utc")
        ):
            raise SeamContractError("INVALID_RUN_RECORD")
        if record["conclusion"] is not None and not isinstance(
            record["conclusion"], str
        ):
            raise SeamContractError("INVALID_RUN_RECORD")
        clean.append(
            {
                "run_id": _int("run_id", record["run_id"], 1),
                "workflow_file": workflow,
                "event": record["event"],
                "status": record["status"],
                "conclusion": record["conclusion"],
                "created_at_utc": record["created_at_utc"],
            }
        )
    verdicts = [
        r
        for r in clean
        if r["event"] == "schedule"
        and r["status"] == "completed"
        and r["conclusion"] is not None
        and r["conclusion"] not in _NEUTRAL
    ]
    verdicts.sort(key=lambda r: (r["created_at_utc"], r["run_id"]), reverse=True)
    failing: list[int] = []
    for rec in verdicts:
        if rec["conclusion"] not in _FAILURES:
            break
        failing.append(rec["run_id"])
    streak = len(failing) + (prior_streak if failing else 0)
    anchor_wf, anchor_id = (
        (clean[0]["workflow_file"] if clean else ""),
        (failing[0] if failing else 0),
    )
    for rec in verdicts:
        if rec["run_id"] == anchor_id:
            anchor_wf = rec["workflow_file"]
            break
    dedup = hashlib.sha256(f"{anchor_wf}:{anchor_id}".encode()).hexdigest()
    return StreakGateDecision(
        streak,
        streak >= threshold and dedup not in seen_incident_keys,
        dedup,
        tuple(failing),
    )
