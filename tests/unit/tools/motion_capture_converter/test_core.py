"""Core contract for the Motion Capture Converter panel (#17901, WP-8):
delegation to the WP-5 converter API plus pre-call input validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline import converter, sinks
from src.shared.python.motion_pipeline.sinks.base import ConversionPlan
from src.tools.motion_capture_converter import core

pytestmark = pytest.mark.unit
_DIGEST = "a" * 64


_BASE = ConversionPlan("exact", (), ("trc", "csv"), _DIGEST, (), _DIGEST)


def _plan(**overrides: Any) -> ConversionPlan:
    return replace(_BASE, **overrides)


def _raises(fn: Any, *args: Any, **kwargs: Any) -> None:
    with pytest.raises(core.PanelValidationError):
        fn(*args, **kwargs)


def test_preview_delegates_dry_run_and_reports_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert core.target_formats() == sinks.list_sinks()
    seen: dict[str, Any] = {}

    def fake(source: Any, destination: Any, **kw: Any) -> ConversionPlan:
        seen.update(source=source, destination=destination, **kw)
        return _plan(fidelity="lossy", dropped_fields=("markers.extra",))

    monkeypatch.setattr(core, "convert", fake)
    preview = core.make_preview("in.trc", "out.csv", allow_lossy=True)
    assert seen == {
        "source": "in.trc",
        "destination": "out.csv",
        "dry_run": True,
        "allow_lossy": True,
    }
    assert preview.fidelity == "lossy"
    assert preview.dropped_fields == ("markers.extra",)
    assert preview.blocked is False and preview.error is None

    def blocked(source: Any, destination: Any, **kw: Any) -> ConversionPlan:
        raise converter.ConversionBlocked("Review ('x',), requires [--allow-lossy]")

    monkeypatch.setattr(core, "convert", blocked)
    preview = core.make_preview("in.trc", "out.csv", allow_lossy=False)
    assert preview.blocked is True and preview.fidelity is None
    assert "allow-lossy" in (preview.error or "")


def test_validation_rejects_bad_flags_paths_and_targets() -> None:
    for bad in (1, 0, "yes", None):
        _raises(core.make_preview, "in.trc", "out.csv", allow_lossy=bad)
        _raises(core.run_conversion, "in.trc", "out.csv", allow_lossy=bad)
        _raises(core.run_conversion, "in.trc", "out.csv", dry_run=bad)
    for bad in ("", "   ", None, 42):
        _raises(core.make_preview, bad, "out.csv", allow_lossy=False)
        _raises(core.make_preview, "in.trc", bad, allow_lossy=False)
    for bad in ("nope", "", True, 3):
        _raises(core.run_conversion, "in.trc", "out.csv", target=bad)


def test_run_conversion_maps_batch_report(monkeypatch: pytest.MonkeyPatch) -> None:
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("a", "ok", {"fidelity": "lossy", "dropped_fields": ["extra"]}),
        ("b", "blocked", {"error": "nope"}),
        ("c", "failed", {"error": "boom"}),
    ]
    files = [
        {"source": f"{s}.trc", "destination": f"o/{s}.csv", "status": st, **kw}
        for s, st, kw in specs
    ]
    report = {"files": files, "summary": {"ok": 1, "blocked": 1, "failed": 1}}
    seen: dict[str, Any] = {}

    def fake_batch(source: Any, destination: Any, **kw: Any) -> dict[str, Any]:
        seen.update(source=str(source), destination=str(destination), **kw)
        return report

    monkeypatch.setattr(core, "convert_batch", fake_batch)
    result = core.run_conversion(
        "inputs", "out", target="csv", allow_lossy=True, dry_run=True
    )
    assert seen == {
        "source": "inputs",
        "destination": "out",
        "to": "csv",
        "allow_lossy": True,
        "dry_run": True,
    }
    assert [r.status for r in result.rows] == ["ok", "blocked", "failed"]
    assert result.rows[0].fidelity == "lossy"
    assert result.rows[1].error == "nope"
    assert result.summary == {"ok": 1, "blocked": 1, "failed": 1}
    assert result.report == report


def test_export_receipt_writes_json_and_rejects_bad_reports(tmp_path: Path) -> None:
    report = {"files": [{"source": "a.trc", "status": "ok"}], "summary": {"ok": 1}}
    written = core.export_receipt(report, tmp_path / "receipt.json")
    assert json.loads(written.read_text(encoding="utf-8")) == report
    bad_reports: list[Any] = [
        [],
        "x",
        1,
        {"files": "nope"},
        {"summary": {}},
        {"files": [1]},
    ]
    for bad in bad_reports:
        _raises(core.export_receipt, bad, tmp_path / "bad.json")
        assert not (tmp_path / "bad.json").exists()
    _raises(core.export_receipt, {**report, "value": float("nan")}, tmp_path / "n.json")
    _raises(core.export_receipt, report, "  ")


def test_panel_has_zero_format_logic() -> None:
    """GUI/core must delegate to ``convert`` only — no parsing/planning seams."""
    root = Path(core.__file__).resolve().parent
    forbidden = [
        "detect_format",
        "load_checked",
        "load_any",
        "ezc3d",
        "inspect_conversion",
        "write_any",
    ]
    for name in ("core.py", "gui.py"):
        text = (root / name).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{name} contains format seam {token!r}"
