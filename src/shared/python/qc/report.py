"""Certified end-of-day QC report package assembly (epic #16082 PR-C2).

Fail-closed: certification requires an all-green gate AND sha256-digested
evidence artifacts. ``package_sha256`` binds every field so a later edit to
a published report is detectable; missing evidence is recorded, never
manufactured into a pass.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.shared.python.qc.gate import QcGateResult, QcStatus

REPORT_SCHEMA = "ud.qc.eod-report.v1"
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_provenance(
    run_id: str, report_date: str, model_id: str, evidence_sha256: Mapping[str, str]
) -> None:
    if not run_id.strip() or not model_id.strip():
        raise ValueError("run_id and model_id must be non-empty")
    try:
        dt.date.fromisoformat(report_date)
    except ValueError as exc:
        raise ValueError("report_date must be an ISO YYYY-MM-DD date") from exc
    if any(
        not artifact.strip() or not _SHA256_RE.match(digest)
        for artifact, digest in evidence_sha256.items()
    ):
        raise ValueError("each evidence entry needs a name and a 64-hex sha256")


def assemble_end_of_day_report(
    result: QcGateResult,
    *,
    run_id: str,
    report_date: str,
    model_id: str,
    evidence_sha256: Mapping[str, str],
    matlab_release: str = "R2025b",
) -> dict[str, Any]:
    """Build the end-of-day report manifest for one gate run.

    Precondition: non-empty ``run_id``/``model_id``, ISO ``report_date`` and
    64-char lowercase-hex digests (else ValueError). Postcondition:
    ``verify_package_sha256`` accepts the result, and ``certified`` is True
    only when no blocker (failing check, unconfigured budget, absent
    evidence digest) remains.
    """
    if not isinstance(result, QcGateResult):
        raise TypeError("result must be a QcGateResult")
    _check_provenance(run_id, report_date, model_id, evidence_sha256)
    n_fail = result.count(QcStatus.FAIL)
    n_unconf = result.count(QcStatus.UNCONFIGURED)
    blockers: list[str] = []
    if n_fail:
        blockers.append(f"{n_fail} five-keyframe QC checks failing")
    if n_unconf:
        blockers.append(f"{n_unconf} checks have no configured budget")
    if not evidence_sha256:
        blockers.append("no sha256-digested evidence artifacts recorded")
    manifest: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "report_date": report_date,
        "run_id": run_id,
        "model_id": model_id,
        "matlab_release": matlab_release,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "summary": {
            "pass": result.count(QcStatus.PASS),
            "fail": n_fail,
            "unconfigured": n_unconf,
            "total": len(result.outcomes),
        },
        "checks": [asdict(o) for o in result.outcomes],
        "evidence_sha256": dict(sorted(evidence_sha256.items())),
        "certified": not blockers,
        "certification_blockers": blockers,
    }
    manifest["package_sha256"] = _canonical_sha256(manifest)
    return manifest


def verify_package_sha256(manifest: Mapping[str, Any]) -> bool:
    """Recompute the binding digest over every field except itself."""
    claimed = manifest.get("package_sha256")
    if not isinstance(claimed, str):
        return False
    body = {key: value for key, value in manifest.items() if key != "package_sha256"}
    return _canonical_sha256(body) == claimed


def write_report_package(manifest: Mapping[str, Any], out_dir: Path) -> Path:
    """Write ``qc_report.json`` after re-verifying the binding digest (the
    certified package is this manifest; renderings derive from it)."""
    if manifest.get("schema") != REPORT_SCHEMA:
        raise ValueError(f"manifest schema must be {REPORT_SCHEMA}")
    if not verify_package_sha256(manifest):
        raise ValueError("package_sha256 does not match manifest content")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "qc_report.json"
    json_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return json_path
