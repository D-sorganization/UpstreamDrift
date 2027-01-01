"""Pinned geometry QC and per-preset evidence. No renderer or registry writes."""

import json
import math
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .adapters import IDENTIFIER

Record = dict[str, Any]
SCHEMA = "fleet-render-qc/1"
LOCKS = ("asset_locks", "dependency_locks")
IDENTITY = ("preset_id", "qc_profile")
TOLERANCES = ("ball_tolerance_m", "shaft_tolerance_m")
RUNNABLE = ("canonical", "verified")


def _require(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(f"Invalid render QC {field}")


def _number(value: Any) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _matches(value: Any, pattern: str = IDENTIFIER) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _validate(data: Record, *, pinned: bool) -> None:
    extra = {"status", *TOLERANCES} if pinned else {"run_id", "commit", "qc_visual"}
    keys = {"keyframes", "frame_count", *IDENTITY, *LOCKS}
    _require(isinstance(data, dict) and data.keys() == keys | extra, "fields")
    for key in IDENTITY:
        _require(_matches(data[key]), key)
    if pinned:
        _require(data["status"] in (*RUNNABLE, "glitchy", "deprecated"), "status")
        for key in TOLERANCES:
            _require(_number(data[key]) and data[key] >= 0, key)
    else:
        _require(_matches(data["run_id"]), "run_id")
        _require(_matches(data["commit"], "[0-9a-f]{40}"), "commit")
        _require(type(data["qc_visual"]) is bool, "qc_visual")
    for key in LOCKS:
        locks = data[key]
        _require(isinstance(locks, dict) and (not pinned or bool(locks)), key)
        for name, digest in locks.items():
            _require(_matches(name, r"\S+") and _matches(digest, "[0-9a-f]{64}"), key)
    count = data["frame_count"]
    _require(type(count) is int and count >= (1 if pinned else 0), "frame_count")
    frames = data["keyframes"]
    _require(isinstance(frames, dict) and (not pinned or bool(frames)), "keyframes")
    for name, frame in frames.items():
        _require(_matches(name) and isinstance(frame, dict), "keyframe")
        _require(frame.keys() == {"ball_pos_m", "shaft_deflection_m"}, "measurements")
        ball = frame["ball_pos_m"]
        _require(
            isinstance(ball, list) and len(ball) == 3 and all(map(_number, ball)),
            "ball",
        )
        _require(_number(frame["shaft_deflection_m"]), "shaft")


def _geometry(profile: Record, observed: Record) -> list[str]:
    errors = (
        [] if profile["frame_count"] == observed["frame_count"] else ["frame_count"]
    )
    actual = observed["keyframes"]
    expected = profile["keyframes"]
    errors.extend(f"keyframe:{key}" for key in sorted(expected.keys() ^ actual.keys()))
    for key in sorted(expected.keys() & actual.keys()):
        a, b = expected[key], actual[key]
        if math.dist(a["ball_pos_m"], b["ball_pos_m"]) > profile["ball_tolerance_m"]:
            errors.append(f"ball_pos_m:{key}")
        delta = a["shaft_deflection_m"] - b["shaft_deflection_m"]
        if abs(delta) > profile["shaft_tolerance_m"]:
            errors.append(f"shaft_deflection_m:{key}")
    return errors


def _attempt(profile: Record, observed: Record) -> Record:
    _validate(observed, pinned=False)
    failures, errors = [], []
    if any(profile[k] != observed[k] for k in IDENTITY):
        failures.append("profile_mismatch")
    elif any(profile[k] != observed[k] for k in LOCKS):
        failures.append("stale_lock")
    elif errors := _geometry(profile, observed):
        failures.append("qc_geometry")
    return observed | {"failures": failures, "geometry_errors": errors}


def _date(value: str) -> date:
    _require(_matches(value, r"\d{4}-\d{2}-\d{2}"), "date")
    return date.fromisoformat(value)


def _effective(status: str, expiry: date | None) -> str:
    return "glitchy" if expiry and status in RUNNABLE else status


def read_quarantine(directory: Path, preset_id: str) -> str | None:
    """Restore only the deadline in a matching, internally consistent receipt."""
    _require(isinstance(directory, Path) and _matches(preset_id), "receipt path")
    path = directory / f"{preset_id}.json"
    _require(not path.is_symlink(), "redirected receipt")
    try:
        prior = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    _require(
        isinstance(prior, dict) and prior.get("schema_version") == SCHEMA, "schema"
    )
    _require(
        prior.get("preset_id") == preset_id and "quarantine_until" in prior, "state"
    )
    profile = prior.get("profile")
    _validate(profile, pinned=True)
    deadline = prior["quarantine_until"]
    expiry = _date(deadline) if deadline is not None else None
    day = _date(prior.get("date"))
    _require(profile["preset_id"] == preset_id, "profile")
    _require(
        prior.get("effective_status") == _effective(profile["status"], expiry), "status"
    )
    _require(prior.get("expired") is (expiry is not None and day >= expiry), "expiry")
    return deadline


def write_receipt(
    directory: Path,
    profile: Record,
    first: Record,
    *,
    today: date,
    replay: Record | None = None,
    scheduled: bool = False,
    quarantine_until: str | None = None,
) -> Record:
    """Replace one preset's JSON receipt and return its evidence and effective status.

    Only the trusted nightly runner sets scheduled. Restore the prior deadline
    independently of the proposed profile. Passing checks never lift quarantine.
    """
    _require(isinstance(directory, Path) and type(today) is date, "destination/date")
    _require(type(scheduled) is bool, "scheduled")
    _validate(profile, pinned=True)
    attempts = [_attempt(profile, first)]
    if replay is not None:
        attempts.append(_attempt(profile, replay))
    failures = {code for a in attempts for code in a["failures"]}
    if replay is not None and (
        first["commit"] != replay["commit"] or first["run_id"] == replay["run_id"]
    ):
        failures.add("invalid_replay")
    status = profile["status"]
    expiry = None
    if quarantine_until is not None:
        expiry = _date(quarantine_until)
        _require((expiry - today).days <= 7, "quarantine horizon")
    elif (
        scheduled
        and status in RUNNABLE
        and replay is not None
        and failures == {"qc_geometry"}
        and set(attempts[0]["geometry_errors"]).intersection(
            attempts[1]["geometry_errors"]
        )
    ):
        expiry = today + timedelta(days=7)
    expired = expiry is not None and today >= expiry
    if expired:
        failures.add("quarantine_expired")
    receipt = {
        "schema_version": SCHEMA,
        "preset_id": profile["preset_id"],
        "qc_profile": profile["qc_profile"],
        "commit": first["commit"],
        "date": today.isoformat(),
        "profile": profile,
        "attempts": attempts,
        "failures": sorted(failures),
        "status": "fail" if failures else "pass",
        "qc_visual": "pass" if all(a["qc_visual"] for a in attempts) else "warn",
        "effective_status": _effective(status, expiry),
        "quarantine_until": expiry.isoformat() if expiry else None,
        "expired": expired,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp) / f"{profile['preset_id']}.json"
        stage.write_text(
            json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.replace(directory / stage.name)
    return receipt
