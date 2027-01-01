"""WP1 (#18326): schemas, registry, one consent-gated chart lane.

Synthetic fixtures only. The headless core is the single operation source;
the CLI is a thin client over :func:`dispatch` (#18328 parity order).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.reporting.report_library import (
    REPORT_DATA_CONTRACT_VERSION,
    ConsentRequiredError,
    ImmutablePackageError,
    LedgerError,
    ReportLibrarySchemaError,
    UnknownFeatureError,
    build_package,
    dispatch,
    get_feature,
    list_features,
    read_ledger,
    validate_options,
    verify_package,
)
from src.shared.python.reporting.report_library.cli import CLI_COMMANDS, main

CONSENT = {
    "consent_id": "consent-synthetic-001",
    "granted": True,
    "scope": "report_build",
    "recorded_utc": "2027-01-01T00:00:00Z",
}


def build_request(**overrides: object) -> dict:
    request = {
        "schema_version": "1.0.0",
        "operation": "build",
        "feature_id": "clubhead_speed_chart",
        "consent_record": dict(CONSENT),
        "inputs": {
            "clubhead_speed": {
                "time_s": [0.0, 0.1, 0.2],
                "values": [10.0, 20.0, 15.0],
                "units": "m/s",
                "frame": "world",
                "source_class": "synthetic",
            }
        },
        "options": {"size": "standard"},
        "package_dir": "pkg-synthetic-1",
        "ledger_path": "ledger.jsonl",
        "recorded_utc": "2027-01-01T00:00:00Z",
    }
    request.update(overrides)
    return request


def test_registry_entry_carries_required_fields() -> None:
    features = list_features()
    assert [f.feature_id for f in features] == ["clubhead_speed_chart"]
    entry = get_feature("clubhead_speed_chart")
    doc = entry.to_dict()
    assert doc["version"]
    assert doc["inputs"] == ("clubhead_speed",)
    assert set(doc["data_products"]) == {"chart_svg", "chart_csv", "chart_data"}
    assert doc["renderer"]
    assert doc["validator"]["tolerance"]["absolute"] >= 0
    assert doc["declared_source_files"]


def test_registry_declared_sources_exist_and_match_lane() -> None:
    entry = get_feature("clubhead_speed_chart")
    root = Path(__file__).resolve().parents[4]
    for rel in entry.declared_source_files:
        assert (root / rel).is_file(), rel
    contract = root / "src/shared/python/reporting/swing_report/plots.py"
    assert contract.is_file()


def test_unknown_feature_is_typed_error() -> None:
    with pytest.raises(UnknownFeatureError):
        get_feature("nope")


def test_options_validated_from_registry_not_client() -> None:
    assert validate_options("clubhead_speed_chart", {"size": "large"}) == {
        "size": "large"
    }
    assert validate_options("clubhead_speed_chart", {}) == {"size": "standard"}
    with pytest.raises(ReportLibrarySchemaError):
        validate_options("clubhead_speed_chart", {"bogus": "x"})  # type: ignore[arg-type]
    with pytest.raises(ReportLibrarySchemaError):
        validate_options("clubhead_speed_chart", {"size": "huge"})  # type: ignore[arg-type]


def test_build_without_consent_record_fails(tmp_path: Path) -> None:
    request = build_request()
    del request["consent_record"]
    with pytest.raises(ConsentRequiredError):
        build_package(request, base_dir=tmp_path)
    assert not (tmp_path / "pkg-synthetic-1").exists()


def test_build_with_denied_consent_fails(tmp_path: Path) -> None:
    consent = dict(CONSENT, granted=False)
    with pytest.raises(ConsentRequiredError):
        build_package(build_request(consent_record=consent), base_dir=tmp_path)


def test_build_then_cache_hit_writes_nothing(tmp_path: Path) -> None:
    first = build_package(build_request(), base_dir=tmp_path)
    assert first["status"] == "built"
    assert first["run_twice_max_abs_diff"] == 0.0
    manifest = json.loads(
        (tmp_path / "pkg-synthetic-1" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["report_data_contract_version"] == REPORT_DATA_CONTRACT_VERSION
    assert manifest["run_twice_variance"]["max_abs_diff"] == 0.0
    snapshot = {
        p: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted((tmp_path / "pkg-synthetic-1").rglob("*"))
        if p.is_file()
    }
    ledger_before = (tmp_path / "ledger.jsonl").read_bytes()

    second = build_package(build_request(), base_dir=tmp_path)
    assert second["status"] == "cache_hit"
    assert second["build_key"] == first["build_key"]
    for path, (content, mtime) in snapshot.items():
        assert path.read_bytes() == content
        assert path.stat().st_mtime_ns == mtime
    assert (tmp_path / "ledger.jsonl").read_bytes() == ledger_before


def test_verify_passes_and_tamper_fails(tmp_path: Path) -> None:
    build_package(build_request(), base_dir=tmp_path)
    ok = verify_package(tmp_path, "pkg-synthetic-1", "ledger.jsonl")
    assert ok["valid"] is True
    chart = tmp_path / "pkg-synthetic-1" / "chart.csv"
    chart.write_text(chart.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    bad = verify_package(tmp_path, "pkg-synthetic-1", "ledger.jsonl")
    assert bad["valid"] is False
    assert bad["violations"]


def test_ledger_is_append_only_and_hash_chained(tmp_path: Path) -> None:
    build_package(build_request(), base_dir=tmp_path)
    entries = read_ledger(tmp_path / "ledger.jsonl")
    assert len(entries) == 1
    assert entries[0]["seq"] == 0
    assert entries[0]["prev_hash"] == "0" * 64
    lines = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("clubhead_speed_chart", "x")
    (tmp_path / "ledger.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerError):
        read_ledger(tmp_path / "ledger.jsonl")


def test_different_build_into_same_package_dir_is_immutable_error(
    tmp_path: Path,
) -> None:
    build_package(build_request(), base_dir=tmp_path)
    changed = build_request()
    changed["inputs"]["clubhead_speed"]["values"] = [1.0, 2.0, 3.0]
    with pytest.raises(ImmutablePackageError):
        build_package(changed, base_dir=tmp_path)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["inputs"]["clubhead_speed"].update(values=[True, 2.0, 3.0]),
        lambda r: r["inputs"]["clubhead_speed"].update(values=[math.nan, 2.0, 3.0]),
        lambda r: r["inputs"]["clubhead_speed"].update(values=[math.inf, 2.0]),
        lambda r: r["inputs"]["clubhead_speed"].update(time_s=[0.0, 0.0, 0.2]),
        lambda r: r["inputs"]["clubhead_speed"].update(source_class="measured"),
        lambda r: r["inputs"]["clubhead_speed"].update(values=[1.0]),
        lambda r: r.update(package_dir="../escape"),
        lambda r: r.update(package_dir="/absolute"),
    ],
)
def test_bad_inputs_rejected(tmp_path: Path, mutate: object) -> None:
    request = build_request()
    mutate(request)  # type: ignore[operator]
    with pytest.raises((ReportLibrarySchemaError, ConsentRequiredError, ValueError)):
        build_package(request, base_dir=tmp_path)


def test_deeply_nested_request_rejected_not_recursion_error(tmp_path: Path) -> None:
    nested: object = "x"
    for _ in range(60):
        nested = [nested]
    request = build_request()
    request["inputs"] = nested  # type: ignore[assignment]
    with pytest.raises(ReportLibrarySchemaError):
        build_package(request, base_dir=tmp_path)


def test_dispatch_operations_and_result_schema(tmp_path: Path) -> None:
    listed = dispatch(
        {"schema_version": "1.0.0", "operation": "list_features"}, base_dir=tmp_path
    )
    assert listed["operation"] == "list_features"
    assert listed["result"]["features"][0]["feature_id"] == "clubhead_speed_chart"

    built = dispatch(build_request(), base_dir=tmp_path)
    assert built["result"]["status"] == "built"

    verified = dispatch(
        {
            "schema_version": "1.0.0",
            "operation": "verify",
            "package_dir": "pkg-synthetic-1",
            "ledger_path": "ledger.jsonl",
        },
        base_dir=tmp_path,
    )
    assert verified["result"]["valid"] is True

    status = dispatch(
        {
            "schema_version": "1.0.0",
            "operation": "status",
            "package_dir": "pkg-synthetic-1",
            "ledger_path": "ledger.jsonl",
        },
        base_dir=tmp_path,
    )
    assert status["result"]["exists"] is True
    assert status["result"]["ledger_entries"] == 1

    ledger = dispatch(
        {
            "schema_version": "1.0.0",
            "operation": "read_ledger",
            "ledger_path": "ledger.jsonl",
        },
        base_dir=tmp_path,
    )
    assert len(ledger["result"]["entries"]) == 1


def test_cli_parity_covers_every_core_operation() -> None:
    # #18328 WP1 step: core+schema+CLI. API/MCP adapters are the next
    # ordered step of #18328 and consume dispatch() unchanged.
    assert set(CLI_COMMANDS) == {
        "list-features",
        "validate-options",
        "build",
        "verify",
        "status",
        "read-ledger",
    }


def test_cli_build_and_verify_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(build_request()), encoding="utf-8")
    assert (
        main(["build", "--request", str(request_path), "--base-dir", str(tmp_path)])
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["result"]["status"] == "built"
    manifest_sha = hashlib.sha256(
        (tmp_path / "pkg-synthetic-1" / "manifest.json").read_bytes()
    ).hexdigest()
    assert out["result"]["manifest_sha256"] == manifest_sha
    assert (
        main(
            [
                "verify",
                "--package-dir",
                "pkg-synthetic-1",
                "--ledger-path",
                "ledger.jsonl",
                "--base-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["result"]["valid"] is True
