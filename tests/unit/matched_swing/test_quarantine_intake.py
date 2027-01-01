from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import os
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.motion_capture.canonical_c3d_exporter import export_markers_to_c3d
from src.shared.python.matched_swing import quarantine_intake as qi
from src.shared.python.matched_swing.quarantine_intake import (
    CANONICAL_MARKER_HZ,
    INSOLE_NATIVE_HZ,
    MAX_C3D_BYTES,
    C3DIntakeConverter,
    CanonicalIntakeRecord,
    InsoleSidecar,
    IntakeScope,
    QuarantineIntakeError,
    QuarantineReceipt,
    RawIntakePayload,
    compute_canonical_sha256,
    run_quarantined_intake,
    validate_in_quarantine,
    verify_roundtrip_invariants,
)
from src.shared.python.motion_pipeline.coordinate_frame import (
    CANONICAL_ZUP_FRAME,
    THREEJS_YUP_FRAME,
    CoordinateFrameSpec,
)
from src.shared.python.motion_pipeline.sources import c3d_adapter
from src.shared.python.motion_pipeline.sources.c3d_adapter import C3DAdapter

pytestmark = pytest.mark.unit


def _canonical_markers(n_frames: int = 96, offset: float = 0.0) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)[:, None]
    pts = np.zeros((n_frames, 2, 3), dtype=np.float64)
    pts[:, 0, :] = np.hstack([0.25 + 0.1 * t + offset, -0.5 + 0.05 * t, 1.2 + 0.02 * t])
    pts[:, 1, :] = np.hstack(
        [0.35 - 0.05 * t + offset, 0.4 + 0.02 * t, 1.15 - 0.03 * t]
    )
    return pts


def _real_c3d_bytes(
    *,
    markers_xyz: np.ndarray,
    channel_names: tuple[str, ...] = ("LSHO", "RSHO"),
    marker_hz: float = CANONICAL_MARKER_HZ,
    declared_unit: str = "mm",
    frame_spec: CoordinateFrameSpec = CANONICAL_ZUP_FRAME,
) -> bytes:
    # Spawn reimports this module to unpickle the child target. Defer test
    # helper imports until use so a shadowing tests package is harmless (#17903).
    from tests.helpers.ezc3d_support import require_ezc3d

    require_ezc3d()
    scale = 1e-3 if declared_unit == "mm" else 1.0
    pts_m = np.asarray(markers_xyz, dtype=np.float64) * scale
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "sample.c3d"
        export_markers_to_c3d(
            pts_m,
            list(channel_names),
            float(marker_hz),
            out,
            units=declared_unit,
            source_frame=frame_spec,
            export_frame=frame_spec,
        )
        return out.read_bytes()


def _make_payload(
    *,
    filename: str = "swing_001.c3d",
    raw_bytes: bytes | None = None,
    declared_unit: str = "mm",
    frame_spec: CoordinateFrameSpec = CANONICAL_ZUP_FRAME,
    marker_hz: float = CANONICAL_MARKER_HZ,
    n_frames: int = 96,
    markers_xyz: np.ndarray | None = None,
    marker_timestamps_s: np.ndarray | None = None,
    channel_names: tuple[str, ...] = ("LSHO", "RSHO"),
    insole: InsoleSidecar | None = None,
    include_insole: bool = True,
    metadata: dict[str, object] | None = None,
    offset: float = 0.0,
) -> RawIntakePayload:
    ts = (
        np.arange(n_frames, dtype=np.float64) / CANONICAL_MARKER_HZ
        if marker_timestamps_s is None
        else marker_timestamps_s
    )
    if markers_xyz is None:
        base_m = _canonical_markers(n_frames, offset=offset)
        in_frame_m = CANONICAL_ZUP_FRAME.transform_points(base_m, target=frame_spec)
        pts = in_frame_m * (1000.0 if declared_unit == "mm" else 1.0)
    else:
        pts = markers_xyz
    if insole is None and include_insole:
        insole = InsoleSidecar(
            timestamps_s=np.arange(10, dtype=np.float64) / INSOLE_NATIVE_HZ,
            cop_norm=np.full((10, 2), 0.5, dtype=np.float64),
            sample_rate_hz=INSOLE_NATIVE_HZ,
        )
    if raw_bytes is None:
        c3d_pts = (
            pts
            if isinstance(pts, np.ndarray)
            and pts.dtype.kind not in ("b", "O")
            and pts.ndim == 3
            and pts.shape[2] == 3
            and np.all(np.isfinite(pts))
            else _canonical_markers(n_frames, offset=offset) * 1000.0
        )
        c3d_unit = declared_unit if declared_unit in ("m", "mm") else "mm"
        c3d_hz = (
            float(marker_hz)
            if not isinstance(marker_hz, bool)
            and isinstance(marker_hz, (int, float))
            and 1.0 <= float(marker_hz) <= 10_000.0
            else CANONICAL_MARKER_HZ
        )
        c3d_ch = (
            channel_names
            if len(set(channel_names)) == len(channel_names)
            and len(channel_names) == c3d_pts.shape[1]
            else ("LSHO", "RSHO")
        )
        raw = _real_c3d_bytes(
            markers_xyz=c3d_pts,
            channel_names=c3d_ch,
            marker_hz=c3d_hz,
            declared_unit=c3d_unit,
            frame_spec=frame_spec,
        )
    else:
        raw = raw_bytes
    return RawIntakePayload(
        filename=filename,
        raw_bytes=raw,
        declared_unit=declared_unit,
        frame_spec=frame_spec,
        marker_hz=marker_hz,
        marker_timestamps_s=ts,
        markers_xyz=pts,
        channel_names=channel_names,
        insole=insole,
        metadata=metadata,
    )


class _SpyConverter:
    def __init__(self) -> None:
        self.call_count = 0
        self._inner = C3DIntakeConverter()

    def convert(
        self, receipt: QuarantineReceipt, payload: RawIntakePayload
    ) -> CanonicalIntakeRecord:
        self.call_count += 1
        return self._inner.convert(receipt, payload)


@pytest.mark.parametrize(
    ("override", "expected_code"),
    [
        ({"raw_bytes": b"\x00\x00" + b"\x00" * 510}, "BAD_MAGIC"),
        ({"raw_bytes": b"\x02\x50" + b"v1".ljust(510, b"\x00")}, "BAD_C3D"),
        ({"filename": "../../escape.c3d"}, "ZIP_SLIP"),
        ({"filename": "."}, "ZIP_SLIP"),
        ({"markers_xyz": np.full((96, 2, 3), np.nan)}, "NON_FINITE"),
        ({"declared_unit": "cm"}, "BAD_UNIT"),
        ({"raw_bytes": b""}, "SIZE_LIMIT"),
    ],
)
def test_stage1_rejects_malformed_payload_with_zero_converter_calls(
    tmp_path: Path, override: dict[str, object], expected_code: str
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    spy = _SpyConverter()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    with pytest.raises(QuarantineIntakeError) as exc_info:
        run_quarantined_intake(_make_payload(**override), scope, spy, store)  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code
    assert spy.call_count == 0
    assert store == {}
    assert not any((tmp_path / "quarantine").rglob("*.c3d"))


@pytest.mark.parametrize(
    ("frame_spec", "declared_unit", "include_insole"),
    [
        (CANONICAL_ZUP_FRAME, "mm", True),
        (THREEJS_YUP_FRAME, "mm", True),
        (CoordinateFrameSpec("+Y", "-Z"), "m", False),
    ],
)
def test_real_c3d_coordinate_and_timing_roundtrip(
    tmp_path: Path,
    frame_spec: CoordinateFrameSpec,
    declared_unit: str,
    include_insole: bool,
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload(
        declared_unit=declared_unit,
        frame_spec=frame_spec,
        include_insole=include_insole,
    )
    spy = _SpyConverter()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    record = run_quarantined_intake(payload, scope, spy, store)
    assert spy.call_count == 1
    assert record.marker_hz == pytest.approx(96.0, rel=1e-9)
    assert record.frame_spec == CANONICAL_ZUP_FRAME
    assert record.markers_zup_m.flags.writeable is False
    assert record.marker_timestamps_s.flags.writeable is False
    expected_m = _canonical_markers(96)
    verify_roundtrip_invariants(record, expected_m, payload.marker_timestamps_s)

    reexported = tmp_path / "reexported.c3d"
    export_markers_to_c3d(
        record.markers_zup_m,
        list(payload.channel_names),
        record.marker_hz,
        reexported,
        units="m",
        source_frame=record.frame_spec,
        export_frame=CANONICAL_ZUP_FRAME,
    )
    reloaded = C3DAdapter().load_with_declarations(reexported)
    reloaded_pts = np.array(
        [
            [
                [f.markers[n].x, f.markers[n].y, f.markers[n].z]
                for n in payload.channel_names
            ]
            for f in reloaded.frames
        ],
        dtype=np.float64,
    )
    assert float(np.max(np.abs(reloaded_pts - expected_m))) <= 1e-6


def test_idempotent_retry_and_corrected_resubmission(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload(declared_unit="mm")
    spy = _SpyConverter()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}

    first = run_quarantined_intake(payload, scope, spy, store)
    second = run_quarantined_intake(payload, scope, spy, store)
    assert first.intake_key == second.intake_key
    assert first.canonical_sha256 == second.canonical_sha256
    assert spy.call_count == 1
    assert len(store) == 1

    # Same raw_bytes with updated insole sidecar must NOT return stale cached record.
    shifted_insole = InsoleSidecar(
        timestamps_s=np.arange(10, dtype=np.float64) / INSOLE_NATIVE_HZ + 0.02,
        cop_norm=np.full((10, 2), 0.75, dtype=np.float64),
        sample_rate_hz=INSOLE_NATIVE_HZ,
    )
    resub = dataclasses.replace(payload, insole=shifted_insole)
    third = run_quarantined_intake(resub, scope, spy, store)
    assert third.intake_key != first.intake_key
    assert third.canonical_sha256 != first.canonical_sha256
    assert spy.call_count == 2
    assert len(store) == 2

    # Same raw_bytes with mismatched declared_unit or markers_xyz must fail closed.
    wrong_unit = dataclasses.replace(payload, declared_unit="m")
    with pytest.raises(QuarantineIntakeError) as exc_unit:
        run_quarantined_intake(wrong_unit, scope, spy, store)
    assert exc_unit.value.code == "BAD_UNIT"

    wrong_pts = dataclasses.replace(payload, markers_xyz=payload.markers_xyz + 50.0)
    with pytest.raises(QuarantineIntakeError) as exc_pts:
        run_quarantined_intake(wrong_pts, scope, spy, store)
    assert exc_pts.value.code == "BAD_C3D"
    assert spy.call_count == 2


def test_quarantine_staging_is_content_addressed_and_isolated(tmp_path: Path) -> None:
    qroot = tmp_path / "quarantine"
    scope = IntakeScope("tenant_a", qroot, "c3d-17893-v1")
    p1 = _make_payload(filename="same.c3d", offset=0.0)
    p2 = _make_payload(filename="same.c3d", offset=0.25)
    r1 = validate_in_quarantine(p1, scope)
    r2 = validate_in_quarantine(p2, scope)

    assert r1.raw_sha256 != r2.raw_sha256
    assert r1.quarantined_path != r2.quarantined_path
    assert hashlib.sha256(r1.quarantined_path.read_bytes()).hexdigest() == r1.raw_sha256
    assert hashlib.sha256(r2.quarantined_path.read_bytes()).hexdigest() == r2.raw_sha256
    assert r1.quarantined_path.parent == (qroot / "tenant_a").resolve()

    # Tenant "." must never write into root and block another tenant.
    dot_scope = IntakeScope(".", qroot, "c3d-17893-v1")
    with pytest.raises(QuarantineIntakeError) as exc_dot:
        validate_in_quarantine(_make_payload(filename="tenant_b"), dot_scope)
    assert exc_dot.value.code == "ZIP_SLIP"
    assert not (qroot / "tenant_b").exists()


def test_stage1_cross_checks_c3d_channels_units_axes_and_timing(
    tmp_path: Path,
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    base = _make_payload(declared_unit="mm", frame_spec=THREEJS_YUP_FRAME)

    bad_ch = dataclasses.replace(base, channel_names=("FAKE1", "FAKE2"))
    with pytest.raises(QuarantineIntakeError) as exc_ch:
        validate_in_quarantine(bad_ch, scope)
    assert exc_ch.value.code == "BAD_CHANNELS"

    bad_frame = dataclasses.replace(base, frame_spec=CANONICAL_ZUP_FRAME)
    with pytest.raises(QuarantineIntakeError) as exc_frame:
        validate_in_quarantine(bad_frame, scope)
    assert exc_frame.value.code == "BAD_FRAME"

    bad_rate_ts = _make_payload(
        marker_hz=96.0,
        marker_timestamps_s=np.arange(96, dtype=np.float64) / 50.0,
    )
    with pytest.raises(QuarantineIntakeError) as exc_rate:
        validate_in_quarantine(bad_rate_ts, scope)
    assert exc_rate.value.code == "BAD_TIMING"

    huge_rate = _make_payload(
        marker_hz=1e6,
        marker_timestamps_s=np.arange(96, dtype=np.float64) / 1e6,
    )
    with pytest.raises(QuarantineIntakeError) as exc_huge:
        validate_in_quarantine(huge_rate, scope)
    assert exc_huge.value.code == "BAD_TIMING"

    offset_insole = InsoleSidecar(
        timestamps_s=np.arange(10, dtype=np.float64) / INSOLE_NATIVE_HZ + 1000.0,
        cop_norm=np.full((10, 2), 0.5, dtype=np.float64),
        sample_rate_hz=INSOLE_NATIVE_HZ,
    )
    with pytest.raises(QuarantineIntakeError) as exc_align:
        validate_in_quarantine(_make_payload(insole=offset_insole), scope)
    assert exc_align.value.code == "BAD_TIMING"


def test_converter_output_validated_before_caching(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload()
    good = C3DIntakeConverter()

    class _MutatingConverter:
        def __init__(self, mutator: object) -> None:
            self._mutator = mutator

        def convert(
            self, receipt: QuarantineReceipt, pl: RawIntakePayload
        ) -> CanonicalIntakeRecord:
            rec = good.convert(receipt, pl)
            return self._mutator(rec)  # type: ignore[operator]

    bad_mutators = [
        lambda r: dataclasses.replace(
            r,
            markers_zup_m=np.zeros((5, 7, 2), dtype=np.float64),
            marker_timestamps_s=np.arange(5, dtype=np.float64) / 96.0,
        ),
        lambda r: dataclasses.replace(r, marker_hz=-3.0),
        lambda r: dataclasses.replace(r, canonical_sha256="garbage"),
        lambda r: dataclasses.replace(r, insole_hz=None, insole_timestamps_s=None),
    ]
    for mut in bad_mutators:
        store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
        with pytest.raises(QuarantineIntakeError) as exc_info:
            run_quarantined_intake(payload, scope, _MutatingConverter(mut), store)
        assert exc_info.value.code == "BAD_CONVERTER_OUTPUT"
        assert store == {}


def test_invalid_input_matrix_fails_closed(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    deep: dict[str, object] = {}
    cur = deep
    for _ in range(20):
        nxt: dict[str, object] = {}
        cur["k"] = nxt
        cur = nxt
    huge_ts: object = np.array([10**400, 0.01, 0.02], dtype=object)
    obj_bools: object = np.full((96, 2, 3), True, dtype=object)
    bad_insole = InsoleSidecar(
        timestamps_s=np.array([0.0, 0.1, 0.1]),
        cop_norm=np.full((3, 2), 0.5),
        sample_rate_hz=10.0,
    )
    bad_cases: list[tuple[RawIntakePayload, str]] = [
        (_make_payload(marker_hz=True), "TYPE_BOOL"),  # type: ignore[arg-type]
        (_make_payload(markers_xyz=np.ones((96, 2, 3), dtype=np.bool_)), "TYPE_BOOL"),
        (_make_payload(markers_xyz=obj_bools), "TYPE_BOOL"),  # type: ignore[arg-type]
        (_make_payload(markers_xyz=np.full((96, 2, 3), np.inf)), "NON_FINITE"),
        (_make_payload(declared_unit="cm"), "BAD_UNIT"),
        (
            _make_payload(marker_timestamps_s=np.array([0.0, 0.01, 0.01, 0.02])),
            "NON_MONOTONIC_TIME",
        ),
        (
            _make_payload(marker_timestamps_s=np.array([0.0, 0.02, 0.01, 0.03])),
            "NON_MONOTONIC_TIME",
        ),
        (_make_payload(raw_bytes=b"\x02\x50" + b"\x00" * MAX_C3D_BYTES), "SIZE_LIMIT"),
        (_make_payload(metadata=cyclic), "DEPTH_OR_CYCLE"),
        (_make_payload(metadata=deep), "DEPTH_OR_CYCLE"),
        (_make_payload(insole=bad_insole), "NON_MONOTONIC_TIME"),
        (_make_payload(channel_names=("LSHO", "LSHO")), "BAD_CHANNELS"),
        (_make_payload(marker_timestamps_s=huge_ts), "NON_FINITE"),  # type: ignore[arg-type]
    ]
    for bad, expected_code in bad_cases:
        with pytest.raises(QuarantineIntakeError) as exc_info:
            validate_in_quarantine(bad, scope)
        assert exc_info.value.code == expected_code

    # Shared acyclic references in metadata must be allowed.
    shared_list = [1, 2, 3]
    receipt = validate_in_quarantine(
        _make_payload(metadata={"a": (), "b": (), "c": shared_list, "d": shared_list}),
        scope,
    )
    assert receipt.frame_count == 96


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    qroot = tmp_path / "quarantine"
    outside = tmp_path / "outside"
    outside.mkdir()
    (qroot / "tenant_a").parent.mkdir(parents=True)
    (qroot / "tenant_a").symlink_to(outside, target_is_directory=True)
    scope = IntakeScope("tenant_a", qroot, "c3d-17893-v1")
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(_make_payload(), scope)
    assert exc_info.value.code == "ZIP_SLIP"


def test_forged_records_fail_roundtrip_verification_independently(
    tmp_path: Path,
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    record = run_quarantined_intake(payload, scope, C3DIntakeConverter(), store)
    expected_m = _canonical_markers(96)

    # 1. Forged marker coordinate ONLY (digest recomputed so 1e-6 m check fires).
    forged_pts = record.markers_zup_m.copy()
    forged_pts[0, 0, 0] += 1e-3
    forged_pts.flags.writeable = False
    forged_pts_rec = dataclasses.replace(
        record,
        markers_zup_m=forged_pts,
        canonical_sha256=compute_canonical_sha256(
            intake_key=record.intake_key,
            raw_sha256=record.raw_sha256,
            marker_hz=record.marker_hz,
            markers_zup_m=forged_pts,
            marker_timestamps_s=record.marker_timestamps_s,
            insole_hz=record.insole_hz,
            insole_timestamps_s=record.insole_timestamps_s,
            frame_spec=record.frame_spec,
        ),
    )
    with pytest.raises(QuarantineIntakeError) as exc_pts:
        verify_roundtrip_invariants(
            forged_pts_rec, expected_m, payload.marker_timestamps_s
        )
    assert exc_pts.value.code == "ROUNDTRIP_MISMATCH"
    assert "exceeds" in str(exc_pts.value)

    # 2. Forged digest ONLY.
    forged_sha = dataclasses.replace(record, canonical_sha256="0" * 64)
    with pytest.raises(QuarantineIntakeError) as exc_sha:
        verify_roundtrip_invariants(forged_sha, expected_m, payload.marker_timestamps_s)
    assert exc_sha.value.code == "ROUNDTRIP_MISMATCH"

    # 3. Forged marker_hz ONLY.
    forged_hz = dataclasses.replace(record, marker_hz=50.0)
    with pytest.raises(QuarantineIntakeError) as exc_hz:
        verify_roundtrip_invariants(forged_hz, expected_m, payload.marker_timestamps_s)
    assert exc_hz.value.code == "ROUNDTRIP_MISMATCH"

    # 4. Forged insole alignment offset ONLY (digest recomputed so alignment fires).
    bad_its = (np.arange(10, dtype=np.float64) / INSOLE_NATIVE_HZ) + 1.0
    bad_its.flags.writeable = False
    forged_align = dataclasses.replace(
        record,
        insole_timestamps_s=bad_its,
        canonical_sha256=compute_canonical_sha256(
            intake_key=record.intake_key,
            raw_sha256=record.raw_sha256,
            marker_hz=record.marker_hz,
            markers_zup_m=record.markers_zup_m,
            marker_timestamps_s=record.marker_timestamps_s,
            insole_hz=record.insole_hz,
            insole_timestamps_s=bad_its,
            frame_spec=record.frame_spec,
        ),
    )
    with pytest.raises(QuarantineIntakeError) as exc_align:
        verify_roundtrip_invariants(
            forged_align, expected_m, payload.marker_timestamps_s
        )
    assert exc_align.value.code == "ROUNDTRIP_MISMATCH"


def test_source_ast_has_zero_bare_assert_and_print() -> None:
    tree = ast.parse(inspect.getsource(qi))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert prints == []


class _ReTimingConverter(C3DIntakeConverter):
    """Real conversion with fields replaced and the digest re-sealed."""

    def __init__(self, **changes: object) -> None:
        self._changes = changes

    def convert(
        self, receipt: QuarantineReceipt, payload: RawIntakePayload
    ) -> CanonicalIntakeRecord:
        record = dataclasses.replace(
            super().convert(receipt, payload),
            **self._changes,  # type: ignore[arg-type]
        )
        return dataclasses.replace(record, canonical_sha256=qi.record_sha256(record))


def _timestamps_with_gap() -> np.ndarray:
    ts = np.arange(96, dtype=np.float64) / CANONICAL_MARKER_HZ
    ts[48:] += 0.09
    return ts


def test_changed_metadata_is_converted_again(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    spy = _SpyConverter()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    base = _make_payload(metadata={"a": 1, "b": {"x", "y"}})
    reordered = dataclasses.replace(base, metadata={"b": {"y", "x"}, "a": 1})
    corrected = dataclasses.replace(base, metadata={"a": 2, "b": {"x", "y"}})
    first = run_quarantined_intake(base, scope, spy, store)
    assert run_quarantined_intake(reordered, scope, spy, store) is first
    assert spy.call_count == 1
    second = run_quarantined_intake(corrected, scope, spy, store)
    assert spy.call_count == 2
    assert second.intake_key != first.intake_key


@pytest.mark.parametrize("metadata", [{"k": object()}, {1: "non-string key"}])
def test_metadata_that_cannot_be_hashed_is_rejected(
    tmp_path: Path, metadata: dict[str, object]
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(_make_payload(metadata=metadata), scope)
    assert exc_info.value.code == "BAD_METADATA"


def test_heavily_shared_metadata_is_validated_in_linear_time(tmp_path: Path) -> None:
    node: object = "leaf"
    for _ in range(qi.MAX_DEPTH - 1):
        node = [node] * 50
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload(metadata={"shared": node})
    assert validate_in_quarantine(payload, scope).frame_count == 96


def test_shared_metadata_still_honours_the_depth_limit(tmp_path: Path) -> None:
    tail: object = "leaf"
    for _ in range(10):
        tail = [tail]
    deep = tail
    for _ in range(10):
        deep = [deep]
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    for metadata in ({"a": tail, "b": deep}, {"a": deep, "b": tail}):
        with pytest.raises(QuarantineIntakeError) as exc_info:
            validate_in_quarantine(_make_payload(metadata=metadata), scope)
        assert exc_info.value.code == "DEPTH_OR_CYCLE"


@pytest.mark.parametrize("name", ["tenant_b.", "tenant_b. .", "tenant_b "])
def test_names_windows_would_alias_to_another_tenant_are_rejected(
    tmp_path: Path, name: str
) -> None:
    qroot = tmp_path / "quarantine"
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(_make_payload(), IntakeScope(name, qroot, "v1"))
    assert exc_info.value.code == "ZIP_SLIP"
    assert not qroot.exists()


def test_stage1_rejects_a_gap_between_marker_frames(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload(
        marker_timestamps_s=_timestamps_with_gap(), include_insole=False
    )
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, scope)
    assert exc_info.value.code == "BAD_TIMING"


@pytest.mark.parametrize(
    ("include_insole", "changes"),
    [
        (False, {"marker_hz": 48.0, "marker_timestamps_s": np.arange(96) / 48.0}),
        (False, {"marker_timestamps_s": _timestamps_with_gap()}),
        (True, {"insole_timestamps_s": np.arange(11) / INSOLE_NATIVE_HZ}),
    ],
    ids=["halved-rate", "marker-gap", "extra-insole-sample"],
)
def test_converter_may_not_retime_the_payload(
    tmp_path: Path, include_insole: bool, changes: dict[str, object]
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    payload = _make_payload(include_insole=include_insole)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        run_quarantined_intake(payload, scope, _ReTimingConverter(**changes), store)
    assert exc_info.value.code == "BAD_CONVERTER_OUTPUT"
    assert store == {}


_WINDOWS_UNSAFE_NAMES = (
    # Reserved devices, in any case, with an extension or padding before it.
    *("CON", "nul", "AUX.c3d", "PRN.tar.c3d", "NUL .c3d", "CONIN$", "conout$.c3d"),
    *("COM1", "com0.c3d", "COM\u00b9", "LPT9.c3d", "lpt\u00b3.c3d"),
    # Alternate data streams and drive-relative names.
    *("tenant_b:evil", "swing.c3d:x", "swing.c3d::$DATA", "C:swing.c3d"),
    # Names Windows aliases by dropping trailing dots and spaces.
    *("tenant_b.", "tenant_b ", "swing.c3d. ", "swing.c3d .", "..."),
    # Characters NTFS forbids, and a name too long to stage behind its digest.
    *("a?b", "a*b", "a<b", "a>b", "a|b", 'a"b', "a" * 300 + ".c3d"),
)


@pytest.mark.parametrize("field", ["tenant_id", "filename"])
@pytest.mark.parametrize("name", _WINDOWS_UNSAFE_NAMES)
def test_windows_unsafe_names_are_rejected_on_every_platform(
    tmp_path: Path, name: str, field: str
) -> None:
    qroot = tmp_path / "quarantine"
    tenant, filename = (name, "a.c3d") if field == "tenant_id" else ("tenant_a", name)
    raw = b"\x02\x50" + b"\x00" * 510
    payload = _make_payload(filename=filename, raw_bytes=raw)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, IntakeScope(tenant, qroot, "v1"))
    assert exc_info.value.code == "ZIP_SLIP"
    assert not qroot.exists()


@pytest.mark.parametrize(
    "name", ["CONSOLE.c3d", "COM10.c3d", "nullable", "swing 001.v2.c3d", "Zo\u00eb"]
)
def test_names_that_only_resemble_devices_are_accepted(name: str) -> None:
    assert qi._safe_name(name, "filename") == name


class _PlantingMetadata(dict[str, object]):
    """Metadata that runs ``plant`` when hashed: after path checks, before staging."""

    def __init__(self, plant: Callable[[], None]) -> None:
        super().__init__(k=1)
        self._plant: Callable[[], None] | None = plant

    def __iter__(self) -> Iterator[str]:
        plant, self._plant = self._plant, None
        if plant is not None:
            plant()
        return super().__iter__()


@pytest.mark.parametrize(
    ("link", "target"),
    [
        ("quarantine", "outside"),
        ("quarantine/tenant_a", "outside"),
        ("quarantine/tenant_a", "missing"),
        ("quarantine/tenant_a", "quarantine/tenant_b"),
    ],
    ids=["root", "tenant", "dangling-tenant", "other-tenant"],
)
def test_link_planted_after_path_checks_is_never_followed(
    tmp_path: Path, link: str, target: str
) -> None:
    (tmp_path / "outside").mkdir()

    def plant() -> None:
        if target == "quarantine/tenant_b":
            (tmp_path / target).mkdir(parents=True)
        (tmp_path / link).parent.mkdir(exist_ok=True)
        (tmp_path / link).symlink_to(tmp_path / target, target_is_directory=True)

    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "v1")
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(_make_payload(metadata=_PlantingMetadata(plant)), scope)
    assert exc_info.value.code == "ZIP_SLIP"
    assert (tmp_path / link).is_symlink()
    assert not (tmp_path / "missing").exists()
    assert list((tmp_path / "outside").iterdir()) == []
    assert not list(tmp_path.rglob("*.c3d"))


def test_link_swapped_in_while_staging_receives_no_client_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside, tenant_dir = tmp_path / "outside", tmp_path / "quarantine" / "tenant_a"
    outside.mkdir()
    real_mkstemp, real_fdopen = tempfile.mkstemp, os.fdopen
    payload = _make_payload()

    def swap_then_mkstemp(*, dir: str, prefix: str, suffix: str) -> tuple[int, str]:
        tenant_dir.rmdir()
        tenant_dir.symlink_to(outside, target_is_directory=True)
        return real_mkstemp(dir=dir, prefix=prefix, suffix=suffix)

    monkeypatch.setattr(qi.tempfile, "mkstemp", swap_then_mkstemp)
    # A read-only handle turns any attempted write into an untyped error.
    monkeypatch.setattr(qi.os, "fdopen", lambda fd, _mode: real_fdopen(fd, "rb"))
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, IntakeScope("tenant_a", tenant_dir.parent, "1"))
    assert exc_info.value.code == "ZIP_SLIP"
    assert list(outside.iterdir()) == []


def test_junction_to_another_tenant_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolution alone must catch it: a junction is not reported as a symlink."""
    qroot = tmp_path / "quarantine"
    (qroot / "tenant_b").mkdir(parents=True)
    (qroot / "tenant_a").symlink_to(qroot / "tenant_b", target_is_directory=True)
    payload = _make_payload()
    monkeypatch.setattr(qi, "_is_link", lambda _path: False)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, IntakeScope("tenant_a", qroot, "v1"))
    assert exc_info.value.code == "ZIP_SLIP"
    assert list((qroot / "tenant_b").iterdir()) == []


def test_windows_junction_as_quarantine_root_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    junction = SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=0xA0000003)
    payload = _make_payload()
    monkeypatch.setattr(Path, "lstat", lambda _self: junction)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, IntakeScope("tenant_a", tmp_path / "q", "v1"))
    assert exc_info.value.code == "ZIP_SLIP"


def test_planted_link_at_the_staged_file_is_rejected(tmp_path: Path) -> None:
    payload, victim = _make_payload(), tmp_path / "victim"
    victim.write_bytes(b"keep")
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "v1")
    staged = validate_in_quarantine(payload, scope).quarantined_path
    staged.unlink()
    staged.symlink_to(victim)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, scope)
    assert exc_info.value.code == "ZIP_SLIP"
    assert victim.read_bytes() == b"keep"


def _abort_child(*_args: object) -> None:
    os.abort()


def _hang_child(*_args: object) -> None:
    time.sleep(60)


@pytest.mark.parametrize("child", [_abort_child, _hang_child])
def test_c3d_parser_that_dies_or_hangs_is_a_typed_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child: Callable[..., None]
) -> None:
    monkeypatch.setattr(qi, "_c3d_child", child)
    if child is _hang_child:
        monkeypatch.setattr(qi, "_C3D_PARSE_TIMEOUT_S", 0.2)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(_make_payload(), IntakeScope("a", tmp_path / "q", "v1"))
    assert exc_info.value.code == "BAD_C3D"
    assert not list(tmp_path.rglob("*.c3d"))


def test_corrupt_c3d_that_segfaults_ezc3d_does_not_kill_the_caller(
    tmp_path: Path,
) -> None:
    """A LABELS parameter naming a group that does not exist crashes ezc3d 1.7."""
    raw = _make_payload().raw_bytes
    corrupt = raw.replace(b"\x06\x05LABELS", b"\x06\x9fLABELS", 1)
    assert corrupt != raw
    payload = _make_payload(raw_bytes=corrupt)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(payload, IntakeScope("a", tmp_path / "q", "v1"))
    assert exc_info.value.code == "BAD_C3D"
    assert not list(tmp_path.rglob("*.c3d"))


def _legacy_parse_c3d(path: str) -> dict[str, object]:
    """Payload of the native wheels that report no units and no screen axes.

    They read ``UNITS`` as empty and scale every file as if it were millimetres.
    """
    from tests.helpers.ezc3d_support import require_ezc3d

    c3d = require_ezc3d().c3d(path)
    point = c3d["parameters"]["POINT"]
    xyz = c3d["data"]["points"][:3].transpose(2, 1, 0) * 1e-3
    return {
        "labels": list(point["LABELS"]["value"]),
        "positions": xyz.reshape(xyz.shape[0], -1).astype(np.float32),
        "n_frames": xyz.shape[0],
        "n_markers": xyz.shape[1],
        "fps": float(point["RATE"]["value"][0]),
        "units": "",
        "events": [],
        "analog": None,
        "force_platforms": [],
    }


def _legacy_rust_child(c3d_path: Path, sender: Connection) -> None:
    """Run the real child entry point as if a legacy native wheel were installed."""
    c3d_adapter._rust_io = SimpleNamespace(parse_c3d=_legacy_parse_c3d)
    c3d_adapter._HAS_RUST = True
    qi._c3d_child(c3d_path, sender)


def _rust_only_child(c3d_path: Path, sender: Connection) -> None:
    c3d_adapter._HAS_EZC3D = False
    _legacy_rust_child(c3d_path, sender)


def test_spawned_parser_survives_shadowed_tests_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh interpreter can resolve a different top-level tests package."""
    payload = _make_payload()
    shadow = tmp_path / "tests"
    shadow.mkdir()
    (shadow / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(qi, "_c3d_child", _legacy_rust_child)

    receipt = validate_in_quarantine(payload, IntakeScope("a", tmp_path / "q", "v1"))
    assert receipt.quarantined_path.read_bytes() == payload.raw_bytes


@pytest.fixture(params=["stubbed_legacy_wheel", "installed_wheel"])
def rust_backend(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make the Rust C3D parser available to the spawned parser process."""
    if request.param == "stubbed_legacy_wheel":
        monkeypatch.setattr(qi, "_c3d_child", _legacy_rust_child)
    else:
        pytest.importorskip("upstream_mocap_io")


@pytest.mark.usefixtures("rust_backend")
def test_yup_file_declared_as_zup_is_rejected_with_rust_present(tmp_path: Path) -> None:
    yup = _make_payload(frame_spec=THREEJS_YUP_FRAME)
    mislabelled = dataclasses.replace(yup, frame_spec=CANONICAL_ZUP_FRAME)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(mislabelled, IntakeScope("a", tmp_path / "q", "v1"))
    assert exc_info.value.code == "BAD_FRAME"
    assert not list(tmp_path.rglob("*.c3d"))


@pytest.mark.usefixtures("rust_backend")
def test_meters_file_declared_as_mm_is_rejected_with_rust_present(
    tmp_path: Path,
) -> None:
    meters = _make_payload(declared_unit="m")
    mislabelled = dataclasses.replace(meters, declared_unit="mm")
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(mislabelled, IntakeScope("a", tmp_path / "q", "v1"))
    assert exc_info.value.code == "BAD_UNIT"
    assert not list(tmp_path.rglob("*.c3d"))


@pytest.mark.usefixtures("rust_backend")
@pytest.mark.parametrize("frame_spec", [CANONICAL_ZUP_FRAME, THREEJS_YUP_FRAME])
def test_meters_file_round_trips_with_rust_present(
    tmp_path: Path, frame_spec: CoordinateFrameSpec
) -> None:
    payload = _make_payload(declared_unit="m", frame_spec=frame_spec)
    record = run_quarantined_intake(
        payload, IntakeScope("a", tmp_path / "q", "v1"), C3DIntakeConverter(), {}
    )
    verify_roundtrip_invariants(
        record, _canonical_markers(), payload.marker_timestamps_s
    )


@pytest.mark.usefixtures("rust_backend")
@pytest.mark.parametrize(
    ("parameter", "expected_code"),
    [(b"UNITS", "BAD_UNIT"), (b"X_SCREEN", "BAD_FRAME"), (b"Y_SCREEN", "BAD_FRAME")],
)
def test_file_without_a_required_declaration_is_rejected(
    tmp_path: Path, parameter: bytes, expected_code: str
) -> None:
    payload = _make_payload()
    renamed = payload.raw_bytes.replace(parameter, b"Q" + parameter[1:], 1)
    assert renamed != payload.raw_bytes
    undeclared = dataclasses.replace(payload, raw_bytes=renamed)
    with pytest.raises(QuarantineIntakeError) as exc_info:
        validate_in_quarantine(undeclared, IntakeScope("a", tmp_path / "q", "v1"))
    assert exc_info.value.code == expected_code


def test_rust_parser_alone_cannot_prove_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qi, "_c3d_child", _rust_only_child)
    with pytest.raises(QuarantineIntakeError, match="ezc3d") as exc_info:
        validate_in_quarantine(_make_payload(), IntakeScope("a", tmp_path / "q", "v1"))
    assert exc_info.value.code == "BAD_C3D"
