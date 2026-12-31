"""Red-first unit tests for RW3 forensic inspector and fail-closed adapter stub (#17412)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.inspect_rw3 import (
    RW3StructuralManifest,
    emit_synthetic_rw3_fixture,
    inspect_rw3,
    main as inspect_rw3_main,
)
from src.shared.python.motion_pipeline.sources import (
    AdapterContractError,
    RW3Adapter,
    UnverifiedRW3SchemaError,
    detect_format,
    list_formats,
    load_any,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_rw3_adapter_registered_and_fails_closed(tmp_path: Path) -> None:
    """RW3Adapter is registered, claims .rw3 case-insensitively, and fails closed."""
    assert "rw3" in list_formats()
    assert issubclass(UnverifiedRW3SchemaError, AdapterContractError)

    sample = tmp_path / "capture.RW3"
    sample.write_bytes(b"RW3SYNTH\x01\x00\x00\x00dummy-payload")

    assert RW3Adapter.supports(sample) is True
    assert RW3Adapter.supports(tmp_path / "capture.c3d") is False
    assert detect_format(sample) is RW3Adapter

    adapter = RW3Adapter()
    with pytest.raises(UnverifiedRW3SchemaError, match="unverified|sample"):
        adapter.metadata(sample)
    with pytest.raises(UnverifiedRW3SchemaError, match="unverified|sample"):
        adapter.load(sample)
    with pytest.raises(UnverifiedRW3SchemaError, match="unverified|sample"):
        load_any(sample)


def test_inspect_rw3_binary_synthetic_fixture_zero_pii(tmp_path: Path) -> None:
    """Synthetic binary .rw3 fixture yields a deterministic zero-PII structural manifest."""
    fixture_path = tmp_path / "secret_player_john_doe_2026.rw3"
    emit_synthetic_rw3_fixture(fixture_path, num_frames=12, rate_hz=240.0)
    raw = fixture_path.read_bytes()

    manifest = inspect_rw3(fixture_path)
    assert isinstance(manifest, RW3StructuralManifest)
    assert manifest.schema_version == "1.0"
    assert manifest.framing == "binary"
    assert manifest.endianness in ("little", "big")
    assert manifest.file_size_bytes == len(raw)
    assert manifest.sha256 == hashlib.sha256(raw).hexdigest()
    assert manifest.rate_hz_hint == pytest.approx(240.0)
    assert manifest.record_stride_bytes is not None and manifest.record_stride_bytes > 0
    assert manifest.handedness_hint == "right_handed_z_up"
    assert manifest.units_hint == "meters"
    assert manifest.channel_count_hint is not None and manifest.channel_count_hint > 0
    assert manifest.synthetic_fixture is True

    dumped = manifest.model_dump_json()
    assert "john_doe" not in dumped.lower()
    assert "secret_player" not in dumped.lower()
    assert str(fixture_path) not in dumped
    assert "frames" not in json.loads(dumped)


def test_inspect_rw3_ascii_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ASCII .rw3 sniffing and CLI flags work without emitting PII or trajectories."""
    ascii_path = tmp_path / "ascii_capture.rw3"
    ascii_path.write_text(
        "SUBJECT: Jane Doe\n"
        "RATE_HZ: 120.0\n"
        "UNITS: mm\n"
        "FRAME_CONVENTION: right_handed_z_up\n"
        "t_s,pelvis_tx,pelvis_ty,pelvis_tz\n"
        "0.000,1.0,2.0,3.0\n"
        "0.008333,1.1,2.1,3.1\n",
        encoding="utf-8",
    )

    manifest = inspect_rw3(ascii_path)
    assert manifest.framing == "ascii"
    assert manifest.endianness is None
    assert manifest.rate_hz_hint == pytest.approx(120.0)
    assert manifest.units_hint == "millimeters"
    assert manifest.handedness_hint == "right_handed_z_up"
    assert manifest.channel_count_hint == 3
    assert "jane" not in manifest.model_dump_json().lower()
    assert "1.1,2.1,3.1" not in manifest.model_dump_json()

    # CLI --emit-synthetic-fixture
    synth_path = tmp_path / "cli_synth.rw3"
    rc_emit = inspect_rw3_main(
        [
            "--emit-synthetic-fixture",
            str(synth_path),
            "--rate-hz",
            "180",
            "--frames",
            "5",
        ]
    )
    assert rc_emit == 0
    assert synth_path.is_file()

    capsys.readouterr()
    rc_inspect = inspect_rw3_main([str(synth_path)])
    assert rc_inspect == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic_fixture"] is True
    assert payload["rate_hz_hint"] == pytest.approx(180.0)


def test_inspect_rw3_preconditions_fail_closed(tmp_path: Path) -> None:
    """Missing files, empty files, and invalid synthetic args fail closed."""
    with pytest.raises(FileNotFoundError):
        inspect_rw3(tmp_path / "missing.rw3")

    empty = tmp_path / "empty.rw3"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        inspect_rw3(empty)

    with pytest.raises(ValueError, match="rate_hz"):
        emit_synthetic_rw3_fixture(tmp_path / "bad.rw3", num_frames=4, rate_hz=0.0)

    with pytest.raises(ValueError, match="num_frames"):
        emit_synthetic_rw3_fixture(tmp_path / "bad2.rw3", num_frames=0, rate_hz=120.0)
