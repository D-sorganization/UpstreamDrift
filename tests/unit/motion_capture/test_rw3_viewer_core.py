"""Unit tests for the zero-dependency offline RW3 viewer core (#17836)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_datasets.eula_guard import scan_paths

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CORE_PATH = _REPO_ROOT / "src" / "motion_capture" / "rw3_viewer" / "core.mjs"
_NODE = shutil.which("node")
_ROWS = ("0\t0\t10\t0\t0\t170", "10\t0\t10\t0\t0\t170", "20\t0\t10\t0\t0\t170")


def _run_core(js_body: str, payload: dict[str, Any] | None = None) -> Any:
    """Execute *js_body* against ``core.mjs`` in Node and return parsed JSON."""
    assert _NODE is not None, "Node.js is required to test rw3_viewer/core.mjs"
    assert _CORE_PATH.is_file(), f"Missing RW3 viewer core module: {_CORE_PATH}"
    script = (
        f"import * as core from {json.dumps(_CORE_PATH.resolve().as_uri())};\n"
        f"const payload = {json.dumps(payload or {})};\n"
        f"const out = await (async () => {{\n{js_body}\n}})();\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        [_NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"Node failed: {proc.stderr.strip()}"
    return json.loads(proc.stdout)


def _synthetic_rw3(
    *,
    declared: int = 2,
    rows: list[str] | tuple[str, ...] = _ROWS,
    units: str = "cms",
    rate: float = 200.0,
    footer: str = "",
) -> str:
    """Synthesize an in-memory AMM sectioned RW3 fixture with trailing tab."""
    header = (
        "\ufeff[Version]\n5.0\tSynthetic Test\n"
        "[Project Name]\nPrivate Athlete Alpha\n[Data Name]\nPrivate Trial 99\n"
        f"[Units]\n{units}\n[Sample Rate]\n{rate:.2f}\n"
        f"[Samples]\n{declared}\n[Items]\n2\n[Subitems]\n3\n[Data]\n"
        "Club|X\tClub|Y\tClub|Z\tHead|X\tHead|Y\tHead|Z\t"
    )
    parts = [header, *rows, *(footer.splitlines() if footer else [])]
    return "\n".join(parts).replace("\n", "\r\n")


def test_parse_strips_trailing_tab_and_preserves_extra_row() -> None:
    """Trailing-tab headers yield exact columns; +1 row is preserved (#17564)."""
    text = _synthetic_rw3(declared=2, footer="[Extra]\n99\t99\t99\t99\t99\t99")
    out = _run_core(
        """
        const p = core.parseRW3(payload.text, 'synth.rw3');
        return {
          columns: p.columns, items: p.items, rowCount: p.rows.length,
          lastRow: Array.from(p.rows[p.rows.length - 1]),
          sampleRate: p.sampleRate, units: p.units,
          integrity: core.computeIntegrity(p),
        };
        """,
        {"text": text},
    )
    expected_cols = ["Club|X", "Club|Y", "Club|Z", "Head|X", "Head|Y", "Head|Z"]
    assert out["columns"] == expected_cols and out["items"] == ["Club", "Head"]
    assert out["rowCount"] == 3 and out["lastRow"] == [20.0, 0.0, 10.0, 0.0, 0.0, 170.0]
    assert out["sampleRate"] == pytest.approx(200.0) and out["units"] == "cms"
    assert out["integrity"] == {
        "observedRows": 3,
        "declaredSamples": 2,
        "sampleDelta": 1,
        "observedCols": 6,
        "expectedCols": 6,
        "colDelta": 0,
        "malformedRows": 0,
        "ok": False,
    }


def test_malformed_and_nan_rows_counted_and_preconditions_fail_closed() -> None:
    """Short, empty-cell, extra-column, and non-finite rows are counted."""
    rows = [
        "0\t0\t10\t0\t0\t170",
        "1\t2\t3",
        "1\tNaN\t3\t4\t5\t6",
        "1\t\t3\t4\t5\t6",
        "1\t2\tInfinity\t4\t5\t6",
        "1\t2\t3\t4\t5\t6\t7",
    ]
    out = _run_core(
        """
        const p = core.parseRW3(payload.text, 'bad.rw3');
        const stats = core.computeChannelStats(p);
        const errors = ['', 'no data', '[Data]\\nA|X\\n'].map((bad) => {
          try { core.parseRW3(bad, 'x.rw3'); return null; } catch (e) { return e.message; }
        });
        return {
          rowCount: p.rows.length, malformedRows: p.malformedRows,
          nanCol1: Number.isNaN(p.rows[2][1]), emptyCol1: Number.isNaN(p.rows[3][1]),
          infCol2: Number.isNaN(p.rows[4][2]), col1NanCount: stats[1].nanCount, errors,
        };
        """,
        {"text": _synthetic_rw3(declared=6, rows=rows)},
    )
    assert out["rowCount"] == 6 and out["malformedRows"] == 5
    assert out["nanCol1"] and out["emptyCol1"] and out["infCol2"]
    assert out["col1NanCount"] == 2
    assert all(isinstance(msg, str) and msg for msg in out["errors"])


def test_direction_cosine_speed_stats_and_projection() -> None:
    """Z = X x Y cross product, m/s speed scaling, stats, and Z-up projection."""
    rows = ("0\t0\t0\t0\t0\t100", "10\t0\t0\t0\t0\t100", "20\t0\t0\t0\t0\t100")
    out = _run_core(
        """
        const s = Math.SQRT1_2;
        let badRejected = false;
        try { core.directionCosineZ(NaN, 0, 0, 0, 1, 0); } catch { badRejected = true; }
        const p = core.parseRW3(payload.text, 'speed.rw3');
        const b = core.computeBounds(p);
        const cam = { yaw: 0, pitch: 0, dist: 300, panX: 0, panY: 0, panZ: 0 };
        return {
          zStd: core.directionCosineZ(1, 0, 0, 0, 1, 0),
          zRot: core.directionCosineZ(s, s, 0, -s, s, 0),
          badRejected, speed: Array.from(core.computeSpeedSeries(p, 'Club')),
          stats: core.computeChannelStats(p)[0],
          lo: core.projectPoint3D(0, 0, 0, b, cam, 800, 600),
          hi: core.projectPoint3D(0, 0, 100, b, cam, 800, 600),
          mm: core.unitScaleToMeters('mm'), m: core.unitScaleToMeters('m'),
        };
        """,
        {"text": _synthetic_rw3(declared=3, units="cms", rate=100.0, rows=rows)},
    )
    assert out["zStd"] == pytest.approx([0.0, 0.0, 1.0])
    assert out["zRot"] == pytest.approx([0.0, 0.0, 1.0]) and out["badRejected"]
    assert out["speed"] == pytest.approx([10.0, 10.0, 10.0])
    assert out["mm"] == pytest.approx(0.001) and out["m"] == pytest.approx(1.0)
    assert out["stats"]["min"] == pytest.approx(0.0)
    assert out["stats"]["max"] == pytest.approx(20.0)
    assert out["stats"]["mean"] == pytest.approx(10.0)
    assert out["stats"]["std"] == pytest.approx(math.sqrt(100.0))
    assert out["hi"]["sy"] < out["lo"]["sy"]


def test_csv_escaping_and_export_contracts() -> None:
    """RFC 4180 escaping handles commas, quotes, newlines, and NaN cells."""
    text = '[Sample Rate]\n100\n[Data]\nClub|X\tHead, "Top"|Z\t\n1.5\tNaN\n2.5\t4.25\n'
    out = _run_core(
        """
        const esc = ['plain', 'a,b', 'a"b', 'line1\\nline2'].map(core.escapeCsvCell);
        const p = core.parseRW3(payload.text, 'esc.rw3');
        const fullCsv = core.buildFullCsv(p);
        const plottedCsv = core.buildPlottedCsv(p, [
          { label: 'Club, Speed', values: new Float64Array([1.25, NaN]) },
        ]);
        return { esc, fullCsv, plottedCsv };
        """,
        {"text": text},
    )
    assert out["esc"] == ["plain", '"a,b"', '"a""b"', '"line1\nline2"']
    assert out["fullCsv"].splitlines() == [
        'frame,time_s,Club|X,"Head, ""Top""|Z"',
        "0,0.000000,1.5,",
        "1,0.010000,2.5,4.25",
    ]
    assert out["plottedCsv"].splitlines() == [
        'frame,time_s,"Club, Speed"',
        "0,0.000000,1.250000",
        "1,0.010000,",
    ]


def test_zero_pii_hygiene_and_synthetic_demo_roundtrip() -> None:
    """Integrity/default metadata omit PII; demo swing parses cleanly; EULA clean."""
    out = _run_core(
        """
        const p = core.parseRW3(payload.text, '/Users/alice/Private_John_Doe.rw3');
        const demo = core.parseRW3(core.generateDemoRW3(), 'Demo_Golf_Swing.rw3');
        return {
          safeMeta: JSON.stringify(core.buildMetadataPayload(p)),
          safeIntegrity: JSON.stringify(core.computeIntegrity(p)),
          demoShape: [demo.items.length, demo.columns.length, demo.rows.length],
          demoIntegrity: core.computeIntegrity(demo),
          skeletonCount: core.SKELETON_PAIRS.length,
        };
        """,
        {"text": _synthetic_rw3(declared=3)},
    )
    for secret in ("Private Athlete Alpha", "Private Trial 99", "John_Doe", "alice"):
        assert secret not in out["safeMeta"] and secret not in out["safeIntegrity"]
    assert out["demoShape"] == [12, 108, 240] and out["skeletonCount"] == 12
    assert out["demoIntegrity"]["ok"] is True
    assert (
        out["demoIntegrity"]["sampleDelta"] == 0
        and out["demoIntegrity"]["colDelta"] == 0
    )
    assert scan_paths([_CORE_PATH.relative_to(_REPO_ROOT)]) == ()
