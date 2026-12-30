from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.matched_swing import quarantine_intake as qi
from src.shared.python.matched_swing.quarantine_intake import (
    CANONICAL_MARKER_HZ,
    INSOLE_NATIVE_HZ,
    MAX_C3D_BYTES,
    CanonicalIntakeRecord,
    InsoleSidecar,
    IntakeScope,
    QuarantineIntakeError,
    QuarantineReceipt,
    RawIntakePayload,
    run_quarantined_intake,
    validate_in_quarantine,
    verify_roundtrip_invariants,
)
from src.shared.python.motion_pipeline.coordinate_frame import CANONICAL_ZUP_FRAME

pytestmark = pytest.mark.unit


def _valid_c3d_bytes(tag: bytes = b"v1") -> bytes:
    return b"\x02\x50" + tag.ljust(510, b"\x00")


def _make_payload(
    *,
    filename: str = "swing_001.c3d",
    raw_bytes: bytes | None = None,
    declared_unit: str = "mm",
    marker_hz: float = CANONICAL_MARKER_HZ,
    n_frames: int = 96,
    markers_xyz: np.ndarray | None = None,
    marker_timestamps_s: np.ndarray | None = None,
    channel_names: tuple[str, ...] = ("LSHO", "RSHO"),
    insole: InsoleSidecar | None = None,
    metadata: dict[str, object] | None = None,
) -> RawIntakePayload:
    ts = (
        np.arange(n_frames, dtype=np.float64) / CANONICAL_MARKER_HZ
        if marker_timestamps_s is None
        else marker_timestamps_s
    )
    pts = (
        np.full((n_frames, 2, 3), 1000.0, dtype=np.float64)
        if markers_xyz is None
        else markers_xyz
    )
    if insole is None:
        insole = InsoleSidecar(
            timestamps_s=np.arange(10, dtype=np.float64) / INSOLE_NATIVE_HZ,
            cop_norm=np.full((10, 2), 0.5, dtype=np.float64),
            sample_rate_hz=INSOLE_NATIVE_HZ,
        )
    return RawIntakePayload(
        filename=filename,
        raw_bytes=_valid_c3d_bytes() if raw_bytes is None else raw_bytes,
        declared_unit=declared_unit,
        frame_spec=CANONICAL_ZUP_FRAME,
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

    def convert(
        self, receipt: QuarantineReceipt, payload: RawIntakePayload
    ) -> CanonicalIntakeRecord:
        self.call_count += 1
        pts_m = (payload.markers_xyz * receipt.unit_scale_to_m).astype(np.float64)
        pts_m.flags.writeable = False
        ts = payload.marker_timestamps_s.astype(np.float64).copy()
        ts.flags.writeable = False
        insole_ts = (
            payload.insole.timestamps_s.astype(np.float64).copy()
            if payload.insole is not None
            else None
        )
        if insole_ts is not None:
            insole_ts.flags.writeable = False
        digest = hashlib.sha256(pts_m.tobytes() + ts.tobytes()).hexdigest()
        return CanonicalIntakeRecord(
            intake_key=receipt.intake_key,
            raw_sha256=receipt.raw_sha256,
            canonical_sha256=digest,
            marker_hz=CANONICAL_MARKER_HZ,
            markers_zup_m=pts_m,
            marker_timestamps_s=ts,
            insole_hz=INSOLE_NATIVE_HZ if insole_ts is not None else None,
            insole_timestamps_s=insole_ts,
            frame_spec=CANONICAL_ZUP_FRAME,
        )


@pytest.mark.parametrize(
    ("override", "expected_code"),
    [
        ({"raw_bytes": b"\x00\x00" + b"\x00" * 510}, "BAD_MAGIC"),
        ({"filename": "../../escape.c3d"}, "ZIP_SLIP"),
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


def test_96hz_c3d_and_10hz_insole_roundtrip_invariants(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload(declared_unit="mm")
    spy = _SpyConverter()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    record = run_quarantined_intake(payload, scope, spy, store)
    assert spy.call_count == 1
    assert record.marker_hz == pytest.approx(96.0, rel=1e-9)
    assert record.insole_hz == pytest.approx(10.0, rel=1e-9)
    assert record.frame_spec == CANONICAL_ZUP_FRAME
    assert record.markers_zup_m.flags.writeable is False
    assert record.marker_timestamps_s.flags.writeable is False
    expected_m = np.full((96, 2, 3), 1.0, dtype=np.float64)
    verify_roundtrip_invariants(record, expected_m, payload.marker_timestamps_s)


def test_idempotent_retry_returns_same_digest_without_duplicates(
    tmp_path: Path,
) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload()
    spy = _SpyConverter()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    first = run_quarantined_intake(payload, scope, spy, store)
    second = run_quarantined_intake(payload, scope, spy, store)
    assert first.intake_key == second.intake_key
    assert first.canonical_sha256 == second.canonical_sha256
    assert spy.call_count == 1
    assert len(store) == 1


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
    bad_insole = InsoleSidecar(
        timestamps_s=np.array([0.0, 0.1, 0.1]),
        cop_norm=np.full((3, 2), 0.5),
        sample_rate_hz=10.0,
    )
    bad_cases = [
        _make_payload(marker_hz=True),  # type: ignore[arg-type]
        _make_payload(markers_xyz=np.ones((96, 2, 3), dtype=np.bool_)),
        _make_payload(markers_xyz=np.full((96, 2, 3), np.inf)),
        _make_payload(declared_unit="cm"),
        _make_payload(marker_timestamps_s=np.array([0.0, 0.01, 0.01, 0.02])),
        _make_payload(marker_timestamps_s=np.array([0.0, 0.02, 0.01, 0.03])),
        _make_payload(raw_bytes=b"\x02\x50" + b"\x00" * MAX_C3D_BYTES),
        _make_payload(metadata=cyclic),
        _make_payload(metadata=deep),
        _make_payload(insole=bad_insole),
        _make_payload(channel_names=("LSHO", "LSHO")),
        _make_payload(marker_timestamps_s=huge_ts),
    ]
    for bad in bad_cases:
        with pytest.raises(QuarantineIntakeError):
            validate_in_quarantine(bad, scope)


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


def test_forged_record_fails_roundtrip_verification(tmp_path: Path) -> None:
    scope = IntakeScope("tenant_a", tmp_path / "quarantine", "c3d-17893-v1")
    payload = _make_payload()
    store: dict[tuple[str, str, str], CanonicalIntakeRecord] = {}
    record = run_quarantined_intake(payload, scope, _SpyConverter(), store)
    expected_m = np.full((96, 2, 3), 1.0, dtype=np.float64)
    forged_pts = record.markers_zup_m.copy()
    forged_pts[0, 0, 0] += 1e-3
    forged = dataclasses.replace(record, markers_zup_m=forged_pts, marker_hz=50.0)
    with pytest.raises(QuarantineIntakeError):
        verify_roundtrip_invariants(forged, expected_m, payload.marker_timestamps_s)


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
