"""Verify a public split-trunk iron replay against the real exporter (#18153)."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from scripts import inertia_showcase_verify as showcase
from src.engines.physics_engines.mujoco.python import inertia_view_export
from src.shared.python.body_part_viz.inertia_export import InertiaView
from src.shared.python.motion_matching.de_leva_trunk import split_bundle
from src.shared.python.motion_matching.same_input import InputBundle

pytestmark = pytest.mark.unit
_IRON = Path(__file__).resolve().parents[1] / "fixtures/club_face/spec_iron7.json"


@pytest.fixture(scope="module")
def source() -> InputBundle:
    spec = _IRON.read_bytes()
    order = tuple(json.loads(spec)["coordinate_order"])
    q = np.zeros((3, len(order)))
    q[:, order.index("TorsoInput")] = [0, 0.01, 0.03]
    return InputBundle(
        spec_bytes=spec,
        coordinate_order=order,
        dt_s=1 / 30,
        q0=q[0],
        v0=q[0],
        efforts=np.zeros_like(q[1:]),
        reference_q=q,
        reference_v=np.zeros_like(q),
        reference_engine="synthetic",
    )


@pytest.fixture(scope="module")
def split(source: InputBundle) -> InputBundle:
    return split_bundle(source)


def _export(tmp_path: Path, bundle: InputBundle, stride: int = 1) -> tuple[Path, Path]:
    path = tmp_path / "unpublished.npz"
    view = tmp_path / "view"
    bundle.save(path)
    assert (
        inertia_view_export.main([str(path), str(view), "--stride", str(stride)]) == 0
    )
    return path, view


def _repin(directory: Path) -> None:
    names = ("inertia_view.json", "inertia_view.npz")
    (directory / "inertia_view.sha256").write_text(
        "".join(
            f"{hashlib.sha256((directory / name).read_bytes()).hexdigest()}  {name}\n"
            for name in names
        )
    )


def test_full_replay_and_separate_random_pose_report(
    split: InputBundle, tmp_path: Path
) -> None:
    path, directory = _export(tmp_path, split)
    before = {file: file.read_bytes() for file in directory.iterdir()}
    bundle, view, report = showcase.verify(path, directory)
    assert before == {file: file.read_bytes() for file in directory.iterdir()}
    assert bundle.spec_bytes == split.spec_bytes
    np.testing.assert_array_equal(bundle.reference_q, split.reference_q)
    assert view.document == json.loads(before[directory / "inertia_view.json"])
    with np.load(directory / "inertia_view.npz", allow_pickle=False) as poses:
        for key in poses.files:
            if key != "trunk_motion":
                np.testing.assert_array_equal(getattr(view, key), poses[key])
    assert bundle.spec_sha256 in report
    assert view.document["trajectory_sha256"] in report
    assert mujoco.mj_versionString() in report
    assert "random poses" in report and "seed 0" in report
    assert "3 replay samples" in report
    assert "Generalized Mass Matrix: pass" in report and "| Segment |" in report
    assert "prior:bruno2015_regional@1" in report and "joint power assumed" in report
    assert str(tmp_path) not in report and path.name not in report


@pytest.mark.parametrize(
    "field",
    [
        "spec_path",
        "spec_sha256",
        "trajectory_sha256",
        "engine_version",
        "build_settings",
        "trunk_motion",
    ],
)
def test_repinned_metadata_must_match_the_rebuilt_model(
    split: InputBundle, tmp_path: Path, field: str
) -> None:
    path, directory = _export(tmp_path, split)
    receipt = directory / "inertia_view.json"
    document = json.loads(receipt.read_bytes())
    document[field] = "changed"
    receipt.write_text(json.dumps(document, indent=2))
    _repin(directory)
    with pytest.raises(ValueError, match="inertia_view.json"):
        showcase.verify(path, directory)


@pytest.mark.parametrize("field", ["sample_ids", "positions_m", "rotations"])
def test_reject_relabelled_or_displaced_frame_even_with_new_checksums(
    split: InputBundle, tmp_path: Path, field: str
) -> None:
    path, directory = _export(tmp_path, split)
    poses = directory / "inertia_view.npz"
    with np.load(poses, allow_pickle=False) as data:
        arrays = dict(data)
    arrays[field].flat[-1] += 1
    np.savez(poses, **arrays)
    _repin(directory)
    with pytest.raises(ValueError, match="inertia_view.npz"):
        showcase.verify(path, directory)


@pytest.mark.parametrize("name", ["inertia_view.sha256", "inertia_solids.csv"])
def test_reject_other_modified_export_files(
    split: InputBundle, tmp_path: Path, name: str
) -> None:
    path, directory = _export(tmp_path, split)
    (directory / name).write_bytes(b"stale")
    with pytest.raises(ValueError, match=name):
        showcase.verify(path, directory)


def test_reject_correctly_exported_subsample(
    split: InputBundle, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="stride"):
        showcase.verify(*_export(tmp_path, split, stride=2))


def test_reject_different_trajectory_same_spec(
    split: InputBundle, tmp_path: Path
) -> None:
    path, directory = _export(tmp_path, split)
    q = split.reference_q.copy()
    q[-1, 0] += 0.05
    replace(split, reference_q=q).save(path)
    with pytest.raises(ValueError, match="inertia_view.json"):
        showcase.verify(path, directory)


def test_reject_unsplit_export(source: InputBundle, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="full-body-v2"):
        showcase.verify(*_export(tmp_path, source))


def test_corrupt_compressed_input_is_an_invalid_bundle(
    split: InputBundle, tmp_path: Path
) -> None:
    path, directory = _export(tmp_path, split)
    data = bytearray(path.read_bytes())
    # The ZIP local header ends with the file name and extra field lengths.
    name_size, extra_size = struct.unpack_from("<HH", data, 26)
    data[30 + name_size + extra_size] = 0x07  # invalid DEFLATE block type
    path.write_bytes(data)
    with pytest.raises(ValueError, match="bundle"):
        showcase.verify(path, directory)


def test_fail_closed_when_drawn_matrices_omit_solids(
    split: InputBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(view: InertiaView, sample: int) -> list[None]:
        return [None] * len(view.semi_axes_m)

    monkeypatch.setattr(showcase, "drawn_matrices", missing)
    with pytest.raises(ValueError, match="parity"):
        showcase.verify(*_export(tmp_path, split))
