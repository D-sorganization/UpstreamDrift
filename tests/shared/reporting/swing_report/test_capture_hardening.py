"""Hardening for #17870: payload caps, declaration confinement, curve guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("jsonschema")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.api.models.swing_report import (
    MAX_CURVE_CHANNELS,
    MAX_CURVE_FRAMES,
    SwingCurves,
)  # noqa: E402
from src.api.routes import swing_report as route  # noqa: E402
from src.shared.python.reporting.swing_report import capture_cli, capture_comparison  # noqa: E402
from src.shared.python.reporting.swing_report import capture_report  # noqa: E402
from tests.shared.reporting.swing_report import _synthetic_swing as syn  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture()
def client() -> TestClient:
    app = FastAPI()
    app.include_router(route.router)
    return TestClient(app, raise_server_exceptions=False)


def _chunks():
    for _ in range(11):
        yield b'{"pad":"' + (b"x" * (1024 * 1024)) + b'"}'


@pytest.mark.parametrize("path", ["/swing-report/capture", "/swing-report/compare"])
def test_chunked_oversized_returns_413(client: TestClient, path: str) -> None:
    resp = client.post(
        path, content=_chunks(), headers={"Transfer-Encoding": "chunked"}
    )
    assert resp.status_code == 413


def test_invalid_content_length_rejected(client: TestClient) -> None:
    resp = client.post(
        "/swing-report/capture", json={"input": {}}, headers={"Content-Length": "x"}
    )
    assert resp.status_code in (400, 422)


def test_curve_frame_and_channel_caps() -> None:
    with pytest.raises(ValidationError):
        SwingCurves(elapsed_ms=[0.0] * (MAX_CURVE_FRAMES + 1), series={})
    many = {
        f"c{i}": {"units": "deg", "values": [1.0], "limits": [0.1]}
        for i in range(MAX_CURVE_CHANNELS + 1)
    }
    with pytest.raises(ValidationError):
        SwingCurves(elapsed_ms=[0.0], series=many)


def _flat_curves(frames: int, channels: int) -> dict[str, Any]:
    """Valid curves on ``frames`` samples, so only their size can be refused."""
    curve = {"units": "deg", "values": [1.0] * frames, "limits": [0.1] * frames}
    return {
        "elapsed_ms": [float(i) for i in range(frames)],
        "series": {f"c{i}": curve for i in range(channels)},
    }


_OVERSIZED = [
    pytest.param(MAX_CURVE_FRAMES + 1, 1, "frames", id="frames"),
    pytest.param(2, MAX_CURVE_CHANNELS + 1, "channels", id="channels"),
]


@pytest.fixture(scope="module")
def swing() -> dict[str, Any]:
    return capture_report.capture_report(syn.make_capture(), label="Swing")


@pytest.mark.parametrize(("frames", "channels", "what"), _OVERSIZED)
@pytest.mark.parametrize("side", ["input", "baseline", "comparison"])
def test_routes_answer_422_for_oversized_curves(
    client: TestClient,
    swing: dict[str, Any],
    side: str,
    frames: int,
    channels: int,
    what: str,
) -> None:
    """Both caps hold on every input, not only on the response model."""
    path, body = "/swing-report/capture", {}
    if side != "input":
        path, body = "/swing-report/compare", {"baseline": swing, "comparison": swing}
    body = {**body, side: {**swing, "curves": _flat_curves(frames, channels)}}
    response = client.post(path, json=body)
    assert response.status_code == 422, response.text
    assert what in response.json()["detail"]


@pytest.mark.parametrize(("frames", "channels", "what"), _OVERSIZED)
def test_curve_caps_fire_before_any_sample_is_read(
    monkeypatch: pytest.MonkeyPatch, frames: int, channels: int, what: str
) -> None:
    def unexpected(*_: Any) -> float:
        raise AssertionError("a sample was read before the size was checked")

    monkeypatch.setattr(capture_report, "finite_scalar", unexpected)
    with pytest.raises(ValueError, match=what):
        capture_report._read_curves(_flat_curves(frames, channels))


def test_curves_at_the_caps_are_accepted() -> None:
    longest = capture_report._read_curves(_flat_curves(MAX_CURVE_FRAMES, 1))
    assert len(longest.elapsed_ms) == MAX_CURVE_FRAMES
    widest = capture_report._read_curves(_flat_curves(2, MAX_CURVE_CHANNELS))
    assert len(widest.series) == MAX_CURVE_CHANNELS


@pytest.mark.parametrize("path", ["/swing-report/capture", "/swing-report/compare"])
def test_deeply_nested_body_returns_422(client: TestClient, path: str) -> None:
    body = "[" * (route.MAX_JSON_DEPTH + 1) + "]" * (route.MAX_JSON_DEPTH + 1)
    response = client.post(path, content=body)
    assert response.status_code == 422
    assert response.json()["detail"] == "request body is nested too deeply"


def _declaration(source: Any) -> dict[str, Any]:
    ctx = {"handedness": "right", "address_s": 0.0, "impact_s": 1.0, "finish_s": 1.2}
    ctx |= {"plane_window_s": [0.8, 1.0], "rotation_limit_rad": 0.01}
    lm = {"segments": {}, "clubhead": "HEAD", "up_axis": "+Z"}
    return {
        "kind": "capture",
        "label": "test",
        "source": source,
        "landmarks": lm,
        "context": ctx,
    }


def test_declaration_rejects_escapes(tmp_path: Path) -> None:
    decl, outside = tmp_path / "decl.json", tmp_path.parent / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    link = tmp_path / "escape.json"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    bad = [
        r"\\server\share\shot.json",
        "//server/share/shot.json",
        "C:/Windows/win.ini",
        "C:shot.json",
    ]
    bad += [
        "/etc/passwd",
        "../outside.json",
        "sub/../../outside.json",
        "escape.json",
        "",
        ".",
    ]
    bad += ["bad\x00name.c3d", 123, None, True]
    for source in bad:
        with pytest.raises(capture_cli.InputError):
            capture_cli._report_from_declaration(decl, _declaration(source))


def test_declaration_rejects_bool_cyclic_and_deep(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises((capture_cli.InputError, ValueError)):
        capture_cli._report_from_declaration(path, cyclic)
    doc = _declaration("shot.c3d")
    doc["context"]["address_s"] = True
    with pytest.raises((capture_cli.InputError, ValueError)):
        capture_cli._report_from_declaration(path, doc)
    deep: dict[str, Any] = {}
    cursor = deep
    for _ in range(64):
        cursor["next"] = {}
        cursor = cursor["next"]
    with pytest.raises((capture_cli.InputError, ValueError)):
        capture_cli._report_from_declaration(path, deep)


def _curve_set(clock, values, limits=None) -> capture_report.CurveSet:
    lim = [0.1] * len(values) if limits is None else limits
    series = {"s": ("deg", np.array(values, float), np.array(lim, float))}
    return capture_report.CurveSet(elapsed_ms=np.array(clock, float), series=series)


def test_compare_curves_rejects_non_monotonic_and_non_finite() -> None:
    base = _curve_set([0.0, 10.0, 20.0], [1.0, 2.0, 3.0])
    bad_sets = [
        _curve_set([0.0, 10.0, 10.0], [1.0, 2.0, 3.0]),
        _curve_set([20.0, 10.0, 0.0], [1.0, 2.0, 3.0]),
    ]
    bad_sets += [
        _curve_set([0.0, 10.0, 20.0], [1.0, np.inf, 3.0]),
        _curve_set([0.0, np.nan, 20.0], [1.0, 2.0, 3.0]),
    ]
    bad_sets.append(_curve_set([0.0, 10.0, 20.0], [1.0, 2.0, 3.0], [0.1, np.inf, 0.1]))
    for bad in bad_sets:
        with pytest.raises(ValueError):
            capture_comparison._compare_curves(base, bad, (0.0, 0.0))
    with pytest.raises(ValueError):
        capture_comparison._compare_curves(base, base, (0.0, np.inf))
    with pytest.raises(ValueError):
        capture_comparison._compare_curves(base, base, (True, 0.0))  # type: ignore[arg-type]


def test_compare_curves_nan_does_not_leak() -> None:
    base = _curve_set([0.0, 5.0, 10.0, 15.0, 20.0], [1.0] * 5)
    other = _curve_set([0.0, 10.0, 20.0], [2.0, np.nan, 4.0])
    result = capture_comparison._compare_curves(base, other, (0.0, 0.0))
    assert result is not None
    comparison = result["series"]["s"]["comparison"]
    assert comparison[0] == pytest.approx(2.0)
    assert comparison[1] is None
    assert comparison[2] is None
    assert comparison[3] is None
    assert comparison[4] == pytest.approx(4.0)


def test_compare_curves_does_not_bridge_interior_nan_gap() -> None:
    """Grid samples inside any interval adjacent to a NaN stay None (P0-1)."""
    base = _curve_set(
        [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0],
        [0.0] * 9,
    )
    other = _curve_set(
        [0.0, 10.0, 20.0, 30.0, 40.0],
        [1.0, 2.0, np.nan, 4.0, 5.0],
    )
    result = capture_comparison._compare_curves(base, other, (0.0, 0.0))
    assert result is not None
    comparison = result["series"]["s"]["comparison"]
    assert comparison[0] == pytest.approx(1.0)
    assert comparison[1] == pytest.approx(1.5)
    assert comparison[2] == pytest.approx(2.0)
    assert comparison[3] is None
    assert comparison[4] is None
    assert comparison[5] is None
    assert comparison[6] == pytest.approx(4.0)
    assert comparison[7] == pytest.approx(4.5)
    assert comparison[8] == pytest.approx(5.0)


def test_numeric_array_rejects_mixed_bool_and_numeric() -> None:
    """Mixed bool+numeric sequences must not upcast to float/int (P0-2)."""
    for bad in (
        [1.0, True],
        [False, 2.0],
        [1, True],
        [0.0, np.bool_(True)],
        (1.0, False),
    ):
        with pytest.raises(ValueError, match="numeric"):
            capture_comparison._numeric_array(bad, "series")
    base = _curve_set([0.0, 10.0], [1.0, 2.0])
    mixed_values = capture_report.CurveSet(
        elapsed_ms=np.array([0.0, 10.0]),
        series={"s": ("deg", [1.0, True], np.array([0.1, 0.1]))},  # type: ignore[dict-item]
    )
    with pytest.raises(ValueError, match="numeric"):
        capture_comparison._compare_curves(base, mixed_values, (0.0, 0.0))


def test_load_input_rejects_deeply_nested_json_before_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI rejects deeply nested JSON before json.loads can RecursionError (P1-1)."""
    deep_file = tmp_path / "deep.json"
    depth = 2_000
    deep_file.write_text(("[" * depth) + "0" + ("]" * depth), encoding="utf-8")

    def fail_if_parsed(*_: Any, **__: Any) -> Any:
        raise AssertionError("json.loads ran before depth check")

    monkeypatch.setattr(capture_cli.json, "loads", fail_if_parsed)
    with pytest.raises(capture_cli.InputError, match="nested too deeply"):
        capture_cli.load_input(deep_file)
    assert capture_cli.main([str(deep_file)]) == capture_cli.EXIT_USAGE


@pytest.mark.parametrize(
    "raw_length",
    ["+10", "-1", "1_000", "10, 10", "x", "", " 10 "],
)
def test_content_length_rejects_non_digit_forms(
    client: TestClient, raw_length: str
) -> None:
    """Content-Length accepts only strict ASCII digits (P1-2)."""
    resp = client.post(
        "/swing-report/capture",
        content=b"{}",
        headers={"Content-Length": raw_length, "Content-Type": "application/json"},
    )
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "headers",
    [
        [(b"content-length", b"2"), (b"content-length", b"2")],
        [(b"content-length", b"2"), (b"content-length", b"99")],
    ],
)
def test_content_length_rejects_duplicate_headers(
    headers: list[tuple[bytes, bytes]],
) -> None:
    """Duplicate Content-Length headers must fail closed with 400 (P1-2)."""
    import asyncio
    from fastapi import HTTPException
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/swing-report/capture",
        "headers": headers,
    }

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    req = Request(scope, receive)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(route._enforce_body_cap(req))
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "source",
    [
        "CON",
        "con",
        "NUL",
        "PRN",
        "AUX",
        "COM1",
        "COM9",
        "LPT1",
        "LPT9",
        "NUL.c3d",
        "sub/CON.json",
        "sub/com1/shot.c3d",
        "CON ",
        "NUL.",
        "foo.c3d:bar",
        "sub/foo.c3d:$DATA",
        "foo.c3d::$DATA",
    ],
)
def test_declaration_rejects_reserved_names_and_ads(
    tmp_path: Path, source: str
) -> None:
    """Windows reserved device names and NTFS ADS are rejected (P1-3)."""
    decl = tmp_path / "decl.json"
    with pytest.raises(capture_cli.InputError):
        capture_cli._confined_source(decl, source)


@pytest.mark.parametrize("source", ["console.c3d", "sub/null_shot.c3d", "com10.c3d"])
def test_declaration_allows_benign_reserved_prefix_names(
    tmp_path: Path, source: str
) -> None:
    decl = tmp_path / "decl.json"
    resolved = capture_cli._confined_source(decl, source)
    assert resolved.is_relative_to(tmp_path.resolve())


def test_compare_curves_rejects_float64_overflow() -> None:
    """Extreme finite clocks or series values that overflow float64 fail closed (P2-1)."""
    base_ok = _curve_set([0.0, 10.0], [1.0, 2.0])
    huge_clock = _curve_set([-1e308, 1e308], [1.0, 2.0])
    with pytest.raises(ValueError, match="overflow"):
        capture_comparison._compare_curves(base_ok, huge_clock, (0.0, 0.0))

    neg_huge = _curve_set([0.0, 10.0], [-1e308, -1e308])
    pos_huge = _curve_set([0.0, 10.0], [1e308, 1e308])
    with pytest.raises(ValueError, match="overflow"):
        capture_comparison._compare_curves(neg_huge, pos_huge, (0.0, 0.0))

    step_huge = _curve_set([0.0, 10.0], [-1e308, 1e308])
    with pytest.raises(ValueError, match="overflow"):
        capture_comparison._compare_curves(step_huge, base_ok, (0.0, 0.0))


@pytest.mark.parametrize("jitter_ms", [-1e-9, 1e-9])
def test_compare_curves_tolerates_clock_rounding(jitter_ms: float) -> None:
    """Rounding between two clocks neither drops an end nor fills a gap."""
    clock = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
    base = _curve_set(clock, [1.0] * 5)
    other = _curve_set(clock + jitter_ms, [2.0, 2.0, np.nan, 2.0, 2.0])
    result = capture_comparison._compare_curves(base, other, (0.0, 0.0))
    assert result is not None
    comparison = result["series"]["s"]["comparison"]
    assert comparison[2] is None
    assert [comparison[i] for i in (0, 1, 3, 4)] == pytest.approx([2.0] * 4)


def test_bool_payload_to_route_fails_closed() -> None:
    with pytest.raises((TypeError, ValueError)):
        route.read_capture_report(True)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        route.compare_capture_reports(True)  # type: ignore[arg-type]
