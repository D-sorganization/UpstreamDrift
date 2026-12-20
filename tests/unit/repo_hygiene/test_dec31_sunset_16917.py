"""Dec 31 sunset renewal (#16917): guards pass across the 2026/2027 boundary.

Contract (Design by Contract):
- Shadow ledger dated entries renewed to 2027-04-30 (14 rows).
- Shared-python ownership exceptions reviewed 2027-03-31 (38 rows).
- Evidence waivers ``ledger-unclassified-historical`` and
  ``receipt-missing-capture-metadata`` expire 2027-02-26 and are scoped to
  enumerated legacy record paths only; a NEW defective receipt still fails.
- Negative control: a fixture expiring 2026-12-31 passes on 2026-12-31 and
  fails on 2027-01-01 naming the expired row.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import yaml

import tests.unit.repo_hygiene.test_no_shadow_of_tools_shared as shadow_guard
import tests.unit.repo_hygiene.test_tools_child_copy_contract as ownership_guard
from src.shared.python.motion_matching.evidence_validator import (
    validate_committed_evidence,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEC31 = date(2026, 12, 31)
_JAN01 = date(2027, 1, 1)
_BOUNDARY = [_DEC31, _JAN01]


def _freeze_shadow_clock(as_of: date, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shadow_guard, "_current_utc_date", lambda: as_of)


@pytest.mark.parametrize("as_of", _BOUNDARY)
def test_shadow_ledger_passes_across_boundary(
    as_of: date, monkeypatch: pytest.MonkeyPatch
) -> None:
    _freeze_shadow_clock(as_of, monkeypatch)
    loaded = shadow_guard._load_ledger()
    dated = {
        name: entry["sunset_date"]
        for name, entry in loaded.items()
        if "sunset_date" in entry
    }
    assert len(dated) == 14
    assert set(dated.values()) == {"2027-04-30"}


def test_shadow_negative_control_expires_after_dec31(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "shadow_modules.yaml"
    ledger.write_text(
        "shadows:\n"
        "  legacy_module:\n"
        "    tracking_issue: 16917\n"
        '    owner: "@D-sorganization/core-maintainers"\n'
        '    sunset_date: "2026-12-31"\n',
        encoding="utf-8",
    )
    _freeze_shadow_clock(_DEC31, monkeypatch)
    assert "legacy_module" in shadow_guard._load_ledger(ledger, repo_root=tmp_path)

    _freeze_shadow_clock(_JAN01, monkeypatch)
    with pytest.raises(AssertionError, match="legacy_module"):
        shadow_guard._load_ledger(ledger, repo_root=tmp_path)


def _freeze_ownership_clock(as_of: date, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeDate(date):
        @classmethod
        def today(cls) -> _FakeDate:
            return _FakeDate(as_of.year, as_of.month, as_of.day)

    monkeypatch.setattr(ownership_guard, "date", _FakeDate)


@pytest.mark.parametrize("as_of", _BOUNDARY)
def test_ownership_exceptions_pass_across_boundary(
    as_of: date, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = yaml.safe_load(
        (
            _REPO_ROOT / "scripts/config/shared_python_ownership_exceptions.yaml"
        ).read_text(encoding="utf-8")
    )
    entries = raw["paths"]
    assert len(entries) == 38
    assert {m["review_date"] for m in entries.values()} == {"2027-03-31"}

    _freeze_ownership_clock(as_of, monkeypatch)
    ownership_guard.test_no_counterpart_files_have_file_level_ownership_manifest()


def test_ownership_negative_control_review_date_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relative = "chat/legacy_owner.py"
    manifest = tmp_path / "shared_python_ownership_exceptions.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "paths": {
                    relative: {
                        "owner": "UpstreamDrift",
                        "rationale": "negative-control fixture expiring 2026-12-31",
                        "tracking_issue": 16917,
                        "review_date": "2026-12-31",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ownership_guard, "_OWNERSHIP_MANIFEST", manifest)
    monkeypatch.setattr(
        ownership_guard, "_require_tools_shared_paths", lambda _paths: set()
    )
    monkeypatch.setattr(
        ownership_guard,
        "_local_only_chat_sidekick_paths",
        lambda _tools_paths: {relative},
    )

    _freeze_ownership_clock(_DEC31, monkeypatch)
    ownership_guard.test_no_counterpart_files_have_file_level_ownership_manifest()

    _freeze_ownership_clock(_JAN01, monkeypatch)
    with pytest.raises(AssertionError, match=relative):
        ownership_guard.test_no_counterpart_files_have_file_level_ownership_manifest()


@pytest.mark.parametrize("as_of", _BOUNDARY)
def test_evidence_waivers_pass_across_boundary(as_of: date) -> None:
    # PR B (this slice): the two driver-g1 receipts no longer carry
    # host-absolute provenance, so no waiver is needed and the scan
    # passes on both sides of the 2026/2027 boundary.
    report = validate_committed_evidence(_REPO_ROOT, today=as_of)
    assert not report.failed, [f"{i.rule} {i.path}" for i in report.issues][:10]


def test_evidence_waivers_scoped_to_enumerated_legacy_paths() -> None:
    payload = json.loads(
        (_REPO_ROOT / "scripts/config/evidence_validation_waivers.json").read_text(
            encoding="utf-8"
        )
    )
    by_id = {w["id"]: w for w in payload["waivers"]}
    ledger_w = by_id["ledger-unclassified-historical"]
    receipt_w = by_id["receipt-missing-capture-metadata"]
    assert ledger_w["expires"] == "2027-02-26"
    assert receipt_w["expires"] == "2027-02-26"
    assert len(ledger_w["paths"]) == 37
    assert len(receipt_w["paths"]) == 12
    # PR B retired the driver-g1 host-path waivers with the receipts
    # themselves rewritten to repo-relative provenance.
    assert "receipt-driver-g1-crocoddyl-rk45-warm-start" not in by_id
    assert "receipt-driver-g1-crocoddyl-rk45-b100-paths" not in by_id


def test_forged_driver_receipt_recomputed_hash_and_host_path_fail() -> None:
    """A forged copy of a fixed receipt must not validate against the ledger.

    Recompute the SHA-256 the ledger pins for each driver-g1 receipt:
    the committed bytes must match, a copy with a reintroduced
    host-absolute path must (a) be flagged by the path validator and
    (b) hash differently from the pinned digest. The forgery mutates
    the committed bytes in place, so the digest change comes solely from
    the rewritten ``warm_start_source`` and not from re-serialisation.
    The repo-relative provenance must also resolve to committed files.
    """
    import hashlib

    from src.shared.python.motion_matching.evidence_validator import (
        validate_receipt_paths,
    )

    ledger = json.loads(
        (_REPO_ROOT / "reports" / "matched_swing_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    pinned = {
        row["receipt_path"]: row["sha256"]
        for row in ledger["rows"]
        if row.get("receipt_path")
        in {
            "evidence/matched/driver_g1_crocoddyl_rk45/receipt.json",
            "evidence/matched/driver_g1_crocoddyl_rk45_b100/receipt.json",
        }
    }
    assert len(pinned) == 2
    for rel, digest in pinned.items():
        raw = (_REPO_ROOT / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, rel
        data = json.loads(raw)
        # Repo-relative provenance must point at committed files.
        attachments = data["attachments_source"]
        warm_start = data["warm_start_source"].removeprefix("candidate:")
        for source in (attachments, warm_start):
            assert not source.startswith("/"), (rel, source)
            assert (_REPO_ROOT / source).is_file(), (rel, source)
        # Forge by mutating the committed bytes directly.
        original = json.dumps(data["warm_start_source"]).encode("utf-8")
        assert raw.count(original) == 1, rel
        forged_value = "candidate:/home/owner/fits/forged.npz"
        forged_bytes = raw.replace(original, json.dumps(forged_value).encode("utf-8"))
        forged = json.loads(forged_bytes)
        assert forged["warm_start_source"] == forged_value, rel
        issues = validate_receipt_paths(rel, forged)
        assert any(i.rule == "host_absolute_provenance" for i in issues), rel
        assert hashlib.sha256(forged_bytes).hexdigest() != digest, rel


def test_new_defective_receipt_still_fails_despite_renewed_waivers(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    receipt_dir = repo / "evidence" / "matched" / "brand_new_receipt"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "receipt.json").write_text(
        json.dumps({"engine": "mujoco", "lane": "matched"}), encoding="utf-8"
    )
    waivers = _REPO_ROOT / "scripts/config/evidence_validation_waivers.json"
    report = validate_committed_evidence(repo, waivers_path=waivers, today=_JAN01)
    assert report.failed
    assert any(
        issue.rule == "missing_taxonomy"
        and issue.path == "evidence/matched/brand_new_receipt/receipt.json"
        for issue in report.issues
    )


def test_evidence_negative_control_expires_after_dec31(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    receipt_dir = repo / "evidence" / "matched" / "legacy_receipt"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "receipt.json").write_text(
        json.dumps({"engine": "mujoco", "lane": "matched"}), encoding="utf-8"
    )
    waivers_path = tmp_path / "waivers.json"
    waivers_path.write_text(
        json.dumps(
            {
                "waivers": [
                    {
                        "id": "negative-control-waiver",
                        "rule": "missing_taxonomy",
                        "path": "evidence/matched/legacy_receipt/receipt.json",
                        "expires": "2026-12-31",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    on_dec31 = validate_committed_evidence(
        repo, waivers_path=waivers_path, today=_DEC31
    )
    assert not on_dec31.failed
    on_jan01 = validate_committed_evidence(
        repo, waivers_path=waivers_path, today=_JAN01
    )
    assert on_jan01.failed
    assert any(
        issue.path.endswith("legacy_receipt/receipt.json") for issue in on_jan01.issues
    )


@pytest.mark.parametrize(
    "malformed_paths",
    [
        "evidence/matched/legacy_receipt/receipt.json",
        None,
        [123],
        {"evidence/matched/legacy_receipt/receipt.json": True},
    ],
)
def test_malformed_waiver_paths_fails_closed(
    tmp_path: Path, malformed_paths: object
) -> None:
    repo = tmp_path / "repo"
    receipt_dir = repo / "evidence" / "matched" / "legacy_receipt"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "receipt.json").write_text(
        json.dumps({"engine": "mujoco", "lane": "matched"}), encoding="utf-8"
    )
    waivers_path = tmp_path / "waivers.json"
    waivers_path.write_text(
        json.dumps(
            {
                "waivers": [
                    {
                        "id": "malformed-paths-waiver",
                        "rule": "missing_taxonomy",
                        "paths": malformed_paths,
                        "expires": "2027-02-26",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = validate_committed_evidence(repo, waivers_path=waivers_path, today=_DEC31)
    assert report.failed
    assert any(
        issue.rule == "missing_taxonomy"
        and issue.path == "evidence/matched/legacy_receipt/receipt.json"
        for issue in report.issues
    )
