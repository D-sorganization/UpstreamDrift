"""Binding of a clip to its actual engine build, with synthetic inputs only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.tools.native_viewer_export.core import ExportResult, ExportSettings
from src.tools.native_viewer_export.render_provenance import (
    BuildRecorder,
    ModelBuild,
    manifest_record,
)

pytestmark = pytest.mark.unit
SPEC = hashlib.sha256(b"original").hexdigest()
EFFECTIVE = hashlib.sha256(b"resolved").hexdigest()
BUNDLE = hashlib.sha256(b"bundle").hexdigest()


def test_worker_preserves_effective_build_and_redacts_local_paths(
    tmp_path: Path,
) -> None:
    build = ModelBuild("mujoco", "3.8.0", SPEC, {"effective_spec_sha256": EFFECTIVE})
    build.write(tmp_path)
    recorder = BuildRecorder()
    recorder.record(ModelBuild.read(tmp_path))
    recorder.record(build)  # two speeds, same build
    settings = ExportSettings(telemetry_path=tmp_path / "local.json", width=640)
    record = recorder.provenance("mujoco", BUNDLE, SPEC, settings)
    assert record["spec_sha256"] == SPEC
    assert record["spec_path"] == f"bundle:sha256:{BUNDLE}#spec"
    assert record["engine_version"] == "3.8.0"
    assert record["build_settings"]["effective_spec_sha256"] == EFFECTIVE
    assert record["render_settings"]["width"] == 640
    assert str(tmp_path) not in json.dumps(record)
    with pytest.raises(ValueError, match="changed"):
        recorder.record(ModelBuild("mujoco", "3.9", SPEC, {"builder": "other"}))


def test_wrong_engine_or_bundle_and_missing_provenance_fail_closed(
    tmp_path: Path,
) -> None:
    recorder = BuildRecorder()
    with pytest.raises(ValueError, match="missing"):
        recorder.provenance("mujoco", BUNDLE, SPEC, ExportSettings())
    recorder.record(ModelBuild("mujoco", "3.8.0", SPEC, {"builder": "mjcf"}))
    for engine, digest in (("drake", SPEC), ("mujoco", EFFECTIVE)):
        with pytest.raises(ValueError, match="match"):
            recorder.provenance(engine, BUNDLE, digest, ExportSettings())
    result = ExportResult("mujoco", {"face_on": tmp_path / "clip.mp4"}, 1)
    with pytest.raises(ValueError, match="provenance"):
        manifest_record(result)
    assert (
        manifest_record(ExportResult("drake", {}, 0, skipped_reason="absent")) is None
    )


@pytest.mark.parametrize(
    "version,digest,options",
    [("", SPEC, {"k": 1}), ("1", "?", {"k": 1}), ("1", SPEC, {})],
)
def test_refuse_incomplete_build(
    version: str, digest: str, options: dict[str, int]
) -> None:
    with pytest.raises(ValueError):
        ModelBuild("mujoco", version, digest, options)


def test_refuse_swapped_bundle_when_assembling_manifest(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.render_provenance import verified_inputs

    bundle = tmp_path / "s.npz"
    bundle.write_bytes(b"bundle")
    entries = [
        {
            "swing": "s",
            "model_provenance": {"spec_path": f"bundle:sha256:{BUNDLE}#spec"},
        }
    ]
    assert verified_inputs({"s": bundle}, entries) == {"s": BUNDLE}
    bundle.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="bundle"):
        verified_inputs({"s": bundle}, entries)
