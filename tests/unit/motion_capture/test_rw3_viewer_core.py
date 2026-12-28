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


def _rw3(
    declared: int = 2,
    rows: list[str] | tuple[str, ...] = _ROWS,
    units: str = "cms",
    rate: float = 200.0,
    footer: str = "",
) -> str:
    """Synthesize an in-memory AMM sectioned RW3 fixture with trailing tab."""
    header = (
        "\ufeff[Version]\n5.0\tSynthetic Test\n[Project Name]\nPrivate Athlete Alpha\n"
        f"[Data Name]\nPrivate Trial 99\n[Units]\n{units}\n[Sample Rate]\n{rate:.2f}\n"
        f"[Samples]\n{declared}\n[Items]\n2\n[Subitems]\n3\n[Data]\n"
        "Club|X\tClub|Y\tClub|Z\tHead|X\tHead|Y\tHead|Z\t"
    )
    return "\n".join([header, *rows, *footer.splitlines()]).replace("\n", "\r\n")


def test_parse_trailing_tab_extra_row_and_malformed_dropouts() -> None:
    """Trailing-tab headers, +1 row, short/NaN/tab-only rows, and fail-closed."""
    bad = "0\t0\t10\t0\t0\t170\n1\t2\t3\n1\tNaN\t3\t4\t5\t6\n1\t\t3\t4\t5\t6\n1\t2\tInfinity\t4\t5\t6\n1\t2\t3\t4\t5\t6\t7"
    drop = "0\t0\t0\t0\t0\t100\n1\t0\t0\t0\t0\t100\n\t\t\t\t\t\n   \n3\t0\t0\t0\t0\t100"
    out = _run_core(
        """
        const p = core.parseRW3(payload.ok, 'synth.rw3'), b = core.parseRW3(payload.bad, 'b.rw3');
        const d = core.parseRW3(payload.drop, 'd.rw3'), dp = core.parseRW3(payload.dp, 'dp.rw3');
        const errors = ['', 'no data', '[Data]\\nA|X\\n'].map((x) => { try { core.parseRW3(x, 'x.rw3'); return null; } catch (e) { return e.message; } });
        return {
          cols: p.columns, items: p.items, rows: p.rows.length, last: Array.from(p.rows[p.rows.length - 1]),
          rate: p.sampleRate, units: p.units, integ: core.computeIntegrity(p),
          bRows: b.rows.length, bBad: b.malformedRows, bCol1NaN: core.computeChannelStats(b)[1].nanCount, errors,
          bNaN: [Number.isNaN(b.rows[2][1]), Number.isNaN(b.rows[3][1]), Number.isNaN(b.rows[4][2])],
          dRows: d.rows.length, dBad: d.malformedRows, dOk: core.computeIntegrity(d).ok,
          dRow2NaN: Array.from(d.rows[2]).every(Number.isNaN), dTime3: core.buildFullCsv(d).split('\\n')[4].split(',')[1],
          dpDelta: core.computeIntegrity(dp).sampleDelta, dpBad: dp.malformedRows, dpOk: core.computeIntegrity(dp).ok,
        };
        """,
        {
            "ok": _rw3(2, footer="[Extra]\n99\t99\t99\t99\t99\t99"),
            "bad": _rw3(6, bad.splitlines()),
            "drop": _rw3(4, drop.splitlines(), "m", 100.0),
            "dp": _rw3(3, drop.splitlines(), "m", 100.0),
        },
    )
    assert out["cols"] == ["Club|X", "Club|Y", "Club|Z", "Head|X", "Head|Y", "Head|Z"]
    assert out["items"] == ["Club", "Head"] and out["rows"] == 3
    assert out["last"] == [20.0, 0.0, 10.0, 0.0, 0.0, 170.0]
    assert out["rate"] == pytest.approx(200.0) and out["units"] == "cms"
    expected_integ = {
        "observedRows": 3,
        "declaredSamples": 2,
        "sampleDelta": 1,
        "observedCols": 6,
    } | {"expectedCols": 6, "colDelta": 0, "malformedRows": 0, "ok": False}
    assert out["integ"] == expected_integ
    assert out["bRows"] == 6 and out["bBad"] == 5 and all(out["bNaN"])
    assert out["bCol1NaN"] == 2 and all(isinstance(e, str) and e for e in out["errors"])
    assert (out["dRows"], out["dBad"], out["dOk"], out["dRow2NaN"]) == (
        4,
        1,
        False,
        True,
    )
    assert out["dTime3"] == "0.030000"
    assert (out["dpDelta"], out["dpBad"], out["dpOk"]) == (1, 1, False)


def test_direction_cosine_speed_stats_and_right_handed_projection() -> None:
    """Z = X x Y, m/s speed, stats, Z-up, and right.(forward x up) == +1."""
    rows = ("0\t0\t0\t0\t0\t100", "10\t0\t0\t0\t0\t100", "20\t0\t0\t0\t0\t100")
    out = _run_core(
        """
        const s = Math.SQRT1_2, eps = 1e-3, dots = [];
        let badRejected = false;
        try { core.directionCosineZ(NaN, 0, 0, 0, 1, 0); } catch { badRejected = true; }
        const p = core.parseRW3(payload.text, 'speed.rw3'), b = core.computeBounds(p);
        const cam0 = { yaw: 0, pitch: 0, dist: 300, panX: 0, panY: 0, panZ: 0 };
        const norm = (v) => { const l = Math.hypot(...v); return v.map((c) => c/l); };
        for (const [yaw, pitch] of [[0,0],[0.6,0.3],[-1.1,0.4],[2.2,-0.5],[1.5,0.8]]) {
          const cam = { ...cam0, yaw, pitch }, pr = (dx, dy, dz) => core.projectPoint3D(b.cx+dx, b.cy+dy, b.cz+dz, b, cam, 800, 600);
          const o = pr(0, 0, 0), px = pr(eps, 0, 0), py = pr(0, eps, 0), pz = pr(0, 0, eps);
          const r = norm([px.sx-o.sx, py.sx-o.sx, pz.sx-o.sx]), u = norm([o.sy-px.sy, o.sy-py.sy, o.sy-pz.sy]);
          const f = norm([px.depth-o.depth, py.depth-o.depth, pz.depth-o.depth]);
          dots.push(r[0]*(f[1]*u[2]-f[2]*u[1]) + r[1]*(f[2]*u[0]-f[0]*u[2]) + r[2]*(f[0]*u[1]-f[1]*u[0]));
        }
        return {
          zStd: core.directionCosineZ(1, 0, 0, 0, 1, 0), zRot: core.directionCosineZ(s, s, 0, -s, s, 0),
          badRejected, speed: Array.from(core.computeSpeedSeries(p, 'Club')),
          stats: core.computeChannelStats(p)[0], dots,
          lo: core.projectPoint3D(0, 0, 0, b, cam0, 800, 600),
          hi: core.projectPoint3D(0, 0, 100, b, cam0, 800, 600),
          mm: core.unitScaleToMeters('mm'), m: core.unitScaleToMeters('m'),
        };
        """,
        {"text": _rw3(3, rows, "cms", 100.0)},
    )
    assert out["zStd"] == pytest.approx([0.0, 0.0, 1.0])
    assert out["zRot"] == pytest.approx([0.0, 0.0, 1.0]) and out["badRejected"]
    assert out["speed"] == pytest.approx([10.0, 10.0, 10.0])
    assert out["mm"] == pytest.approx(0.001) and out["m"] == pytest.approx(1.0)
    st = out["stats"]
    assert [st["min"], st["max"], st["mean"], st["std"]] == pytest.approx(
        [0.0, 20.0, 10.0, math.sqrt(100.0)]
    )
    assert out["hi"]["sy"] < out["lo"]["sy"]
    assert all(d == pytest.approx(1.0, abs=1e-4) for d in out["dots"])


def test_csv_zero_pii_and_synthetic_demo_roundtrip() -> None:
    """RFC 4180 CSV, zero PII, right-handed demo framing, unit Club axes, EULA."""
    esc_t = '[Sample Rate]\n100\n[Data]\nClub|X\tHead, "Top"|Z\t\n1.5\tNaN\n2.5\t4.25\n'
    out = _run_core(
        """
        const esc = ['plain', 'a,b', 'a"b', 'line1\\nline2'].map(core.escapeCsvCell);
        const ep = core.parseRW3(payload.esc, 'esc.rw3'), p = core.parseRW3(payload.pii, '/Users/alice/Private_John_Doe.rw3');
        const demo = core.parseRW3(core.generateDemoRW3(), 'Demo_Golf_Swing.rw3'), db = core.computeBounds(demo), r0 = demo.rows[0];
        const cam0 = { yaw: 0, pitch: 0, dist: 300, panX: 0, panY: 0, panZ: 0 };
        const lm = demo.itemMap.LUprArm, rm = demo.itemMap.RUprArm, cm = demo.itemMap.Club;
        const left = core.projectPoint3D(r0[lm.X], r0[lm.Y], r0[lm.Z], db, cam0, 800, 600);
        const right = core.projectPoint3D(r0[rm.X], r0[rm.Y], r0[rm.Z], db, cam0, 800, 600);
        let minY = Infinity, minZ = Infinity;
        for (const row of demo.rows) {
          minY = Math.min(minY, Math.hypot(row[cm.Yx], row[cm.Yy], row[cm.Yz]));
          minZ = Math.min(minZ, Math.hypot(...core.directionCosineZ(row[cm.Xx], row[cm.Xy], row[cm.Xz], row[cm.Yx], row[cm.Yy], row[cm.Yz])));
        }
        return {
          esc, fullCsv: core.buildFullCsv(ep),
          plottedCsv: core.buildPlottedCsv(ep, [{ label: 'Club, Speed', values: new Float64Array([1.25, NaN]) }]),
          safeMeta: JSON.stringify(core.buildMetadataPayload(p)), safeInteg: JSON.stringify(core.computeIntegrity(p)),
          demoShape: [demo.items.length, demo.columns.length, demo.rows.length],
          demoInteg: core.computeIntegrity(demo), skel: core.SKELETON_PAIRS.length,
          leftSx: left.sx, rightSx: right.sx, minY, minZ,
        };
        """,
        {"esc": esc_t, "pii": _rw3(3)},
    )
    assert out["esc"] == ["plain", '"a,b"', '"a""b"', '"line1\nline2"']
    assert out["fullCsv"] == (
        'frame,time_s,Club|X,"Head, ""Top""|Z"\n0,0.000000,1.5,\n1,0.010000,2.5,4.25'
    )
    assert out["plottedCsv"] == (
        'frame,time_s,"Club, Speed"\n0,0.000000,1.250000\n1,0.010000,'
    )
    for s in ("Private Athlete Alpha", "Private Trial 99", "John_Doe", "alice"):
        assert s not in out["safeMeta"] and s not in out["safeInteg"]
    assert out["demoShape"] == [12, 108, 240] and out["skel"] == 12
    assert out["demoInteg"]["ok"] is True
    assert out["demoInteg"]["sampleDelta"] == 0 and out["demoInteg"]["colDelta"] == 0
    assert out["leftSx"] < 400.0 < out["rightSx"]
    assert [out["minY"], out["minZ"]] == pytest.approx([1.0, 1.0], abs=1e-3)
    assert scan_paths([_CORE_PATH.relative_to(_REPO_ROOT)]) == ()


def test_units_rate_null_semantics_and_prototype_safety() -> None:
    """Unit map matches inspector, invalid/missing rate/units stay null, safe keys."""
    rows = ("0\t0\t0\t0\t0\t100", "10\t0\t0\t0\t0\t100")
    data = "[Data]\nClub|X\tClub|Y\tClub|Z\n0\t0\t0\n10\t0\t0\n"
    bad_rates = [f"[Units]\ncms\n{data}"] + [
        f"[Units]\ncms\n[Sample Rate]\n{r}\n{data}"
        for r in ("garbage", "0", "-5", "100abc")
    ]
    out = _run_core(
        """
        const err = (fn) => { try { fn(); return false; } catch { return true; } };
        const scales = ['m','meter','meters','cm','cms','Centimeters','mm','millimeters','inches','feet','','__proto__'].map(core.unitScaleToMeters);
        const cmP = core.parseRW3(payload.cm, 'cm.rw3'), inP = core.parseRW3(payload.inT, 'in.rw3');
        const badRates = payload.badRates.map((t) => {
          const p = core.parseRW3(t, 'r.rw3'), m = core.buildMetadataPayload(p);
          return [p.sampleRate, p.sampleRateAssumed, p.playbackRate, m.sample_rate_hz,
            m.integrity_ok, err(() => core.computeSpeedSeries(p, 'Club')), core.buildFullCsv(p).split('\\n')[1].split(',')[1]];
        });
        const nu = core.parseRW3(payload.noUnit, 'nu.rw3'), nuM = core.buildMetadataPayload(nu);
        const proto = core.parseRW3(payload.proto, 'proto.rw3'), dup = core.parseRW3(payload.dup, 'dup.rw3');
        return {
          scales, cmSpeed: Array.from(core.computeSpeedSeries(cmP, 'Club')), cmOk: core.computeIntegrity(cmP).ok,
          inRes: [core.computeIntegrity(inP).ok, err(() => core.computeSpeedSeries(inP, 'Club'))], badRates,
          nu: [nu.units, nuM.units, nuM.unit_scale_m, nuM.integrity_ok, err(() => core.computeSpeedSeries(nu, 'Club'))],
          polluted: ({}).X !== undefined, protoItems: proto.items, dupOk: core.computeIntegrity(dup).ok,
        };
        """,
        {
            "cm": _rw3(2, rows, "Centimeters", 100.0),
            "inT": _rw3(2, rows, "inches", 100.0),
            "badRates": bad_rates,
            "noUnit": f"[Sample Rate]\n100\n{data}",
            "proto": "[constructor]\nv\n[__proto__]\np\n[Units]\nm\n[Sample Rate]\n100\n[Data]\n__proto__|X\tconstructor|X\tClub|X\n1\t2\t3\n",
            "dup": "[Units]\nm\n[Sample Rate]\n100\n[Data]\nClub|X\tClub|X\n1\t2\n",
        },
    )
    want_scales = [1, 1, 1, 0.01, 0.01, 0.01, 0.001, 0.001, None, None, None, None]
    assert out["scales"] == want_scales and out["cmOk"] is True
    assert out["cmSpeed"] == pytest.approx([10.0, 10.0]) and out["inRes"] == [
        False,
        True,
    ]
    assert all(r == [None, True, 240, None, False, True, ""] for r in out["badRates"])
    assert out["nu"] == [None, None, None, False, True]
    assert out["polluted"] is False and out["dupOk"] is False
    assert out["protoItems"] == ["__proto__", "constructor", "Club"]
