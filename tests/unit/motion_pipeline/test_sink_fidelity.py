"""Inspect and export use the same field policy and retain conversion history."""

import hashlib
import json
from pathlib import Path

import pytest
from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.contracts import MarkerTrajectory
from src.shared.python.motion_pipeline.sources import load_any

from tests.helpers.ezc3d_support import require_ezc3d

from .test_sinks_bvh_17412 import _make_bvh_trajectory
from .test_sinks_mvnx_17412 import _sample_trajectory
from .test_sinks_opensim_17412 import _make_joint_trajectory
from .test_sinks_trc_17412 import _sample_markers

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", sinks.list_sinks())
def test_preview_matches_receipt(name: str, tmp_path: Path) -> None:
    sink = sinks.get_sink(name)
    dst = tmp_path / ("sample" + sink.file_extensions[0])
    factories = {"bvh": _make_bvh_trajectory, "opensim_sto_mot": _make_joint_trajectory}
    payload = (
        factories[name](with_qdot=True)
        if name in factories
        else _sample_trajectory(with_calibration=True)
    )
    if name == "rw3":
        assert isinstance(payload, MarkerTrajectory)
        basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        payload.rotations = [
            dict.fromkeys(payload.marker_names, basis) for _ in payload.frames
        ]
    plan = sinks.inspect_conversion(payload, name)
    assert not list(tmp_path.iterdir())
    field = "qdot" if name in factories else "calibration"
    if name == "json":
        assert plan.fidelity == "exact" and not plan.remedies
    else:
        assert field in plan.dropped_fields and "allow_lossy" in plan.remedies
        with pytest.raises(sinks.LossyConversionError, match=field):
            sinks.write_any(payload, dst)
        assert not list(tmp_path.iterdir())
    if name == "c3d":
        require_ezc3d()
    result = sinks.write_any(payload, dst, allow_lossy=True)
    doc = json.loads(Path(f"{dst}.receipt.json").read_text())
    assert plan.fidelity == result.fidelity == doc["fidelity"]
    assert plan.dropped_fields == result.dropped_fields == tuple(doc["dropped_fields"])
    assert doc["schema_version"] == result.schema_version == 1
    assert len(result.source_hash) == 64 and doc["source_hash"] == result.source_hash
    assert doc["transform_chain"] == [name]


def test_chain_checks_intermediate_bytes(tmp_path: Path) -> None:
    src, mid, dst = (tmp_path / name for name in ("a.trc", "b.trc", "c.json"))
    sinks.write_any(_sample_markers(), src)
    Path(f"{src}.receipt.json").unlink()  # first external input
    first = sinks.write_any(load_any(src), mid, source_path=src)
    second = sinks.write_any(load_any(mid), dst, source_path=mid)
    assert (
        second.source_hash
        == first.source_hash
        == hashlib.sha256(src.read_bytes()).hexdigest()
    )
    assert second.transform_chain == ("trc", "json")
    payload = load_any(mid)
    mid.write_bytes(mid.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash"):
        sinks.write_any(payload, dst, source_path=mid)


def test_loss_history_survives_exact_step(tmp_path: Path) -> None:
    mid = tmp_path / "b.trc"
    sinks.write_any(_sample_markers(with_calibration=True), mid, allow_lossy=True)
    payload = load_any(mid)
    plan = sinks.inspect_conversion(payload, "json", source_path=mid)
    result = sinks.write_any(payload, tmp_path / "c.json", source_path=mid)
    assert plan.fidelity == result.fidelity == "lossy"
    assert result.dropped_fields == ("calibration",)
    assert not plan.remedies  # consent was required at the loss, not again on reload


@pytest.mark.parametrize("key", ["schema_version", "source_hash", "transform_chain"])
def test_incomplete_history_cannot_certify_a_chain(tmp_path: Path, key: str) -> None:
    mid, dst = tmp_path / "b.trc", tmp_path / "c.json"
    sinks.write_any(_sample_markers(), mid)
    sidecar = Path(f"{mid}.receipt.json")
    doc = json.loads(sidecar.read_text())
    del doc[key]
    sidecar.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        sinks.write_any(load_any(mid), dst, source_path=mid)
    assert not dst.exists()


def test_missing_joint_policy_refuses_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sinks.BVHSinkAdapter, "joint_losses")
    with pytest.raises(sinks.UnsupportedSinkFormatError, match="joint"):
        sinks.inspect_conversion(_make_bvh_trajectory(), "bvh")
