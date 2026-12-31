"""Synthetic revolute axes and matched pulse outcomes for #17552."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.engines.common.directional_authority import directional_authority
from src.engines.common.swing_atlas import Frame, Provenance, export_atlas

pytestmark = pytest.mark.unit
SOURCE = {
    "data_kind": "synthetic",
    "ud_commit": "a" * 40,
    "run_id": "rod-1",
    "protocol_revision": "b" * 40,
    "tolerance": 1e-10,
    "penalty": 1,
}
PROTOCOL = Provenance.model_validate(SOURCE)


def frame(swing="s1", trunk="coupled", **updates):
    # One unit inertia per hinge. A one-second unit pulse recovers each arm.
    jac = np.array([[1, 3, 2], [0, 0, 0], [0, 0, 0]])
    authority = directional_authority(
        jacobian=jac,
        response=np.eye(3),
        direction=[1, 0, 0],
        bounds=[[-1, 1]] * 3,
        joints=("a", "b", "c"),
        frame="world",
        direction_frame="world",
        units=("m", "N m"),
    )
    return Frame.model_validate(
        {
            "swing": swing,
            "trunk": trunk,
            "phase": 0.5,
            "contact": "hard_box_verified",
            "authority": authority,
            "direction": (1, 0, 0),
            "residual": (3, 0, 0),
            "geometry": tuple(map(tuple, jac.T)),
            "torque": (-1, 0.5, 0),
            "sensitivity": (1, 3, 2),
            "frozen": (1, 3, 2),
        }
        | updates
    )


def test_exact_null_and_publication_tables(tmp_path: Path) -> None:
    frames = [frame(s, t) for s in ("s2", "s1") for t in ("free", "coupled")]
    export_atlas(tmp_path / "a", frames, PROTOCOL)
    export_atlas(tmp_path / "b", frames[::-1], PROTOCOL)
    for path in (tmp_path / "a").iterdir():
        assert path.read_bytes() == (tmp_path / "b" / path.name).read_bytes()

    def read(name):
        return json.loads((tmp_path / "a" / f"{name}.json").read_bytes())

    manifest = read("bundle_manifest")
    assert manifest["schema_version"] == "affinedrift.reproducibility-bundle/v1"
    assert manifest["source"]["commit"] == SOURCE["ud_commit"]
    assert manifest["bundle_id"] == SOURCE["run_id"]
    assert Provenance.model_validate(read("provenance")) == PROTOCOL
    for entry in manifest["artifacts"]:
        data = (tmp_path / "a" / entry["path"]).read_bytes()
        assert len(data) == entry["byte_size"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    assert read("contours")["levels"] == [0.05, 0.2]
    for result in manifest["declared_results"]:
        assert read("counts")[result["evidence_key"]] == result["value"]
    rows = read("observations")
    assert len(rows) == 12
    assert [r["null_rank"] for r in rows] == [3, 1, 2] * 4
    assert all(r["arm"] == r["A_j"] == r["S_j"] and r["gain"] == 0 for r in rows)
    assert all(r["rho"] == 1 for r in read("heatmaps"))
    assert read("supports")[0]["zonotope"] == 6
    assert read("supports")[0]["ellipsoid"] == pytest.approx(np.sqrt(14))
    assert read("realized")[0]["acceleration"] == [-1, 0, 0]
    assert read("realized")[0]["alignment"] == 1
    assert read("inverse")[0]["bounded"] == {"a": 2, "b": 0, "c": 1}
    assert read("inverse")[0]["subset"] == ["b"]


def test_exclusions_and_undefined_gain(tmp_path: Path) -> None:
    statuses = ("contact_switch_excluded", "missing_impact", 0)
    f = frame(sensitivity=statuses, frozen=(1, 3, 0))
    export_atlas(tmp_path / "run", [f], PROTOCOL)
    rows = json.loads((tmp_path / "run/exclusions.json").read_bytes())
    assert [(r["joint"], r["reason"]) for r in rows] == list(
        zip("ab", statuses[:2], strict=True)
    )
    heat = json.loads((tmp_path / "run/heatmaps.json").read_bytes())[0]
    assert heat["rho"] is None and heat["gain"] == [None] * 3


@pytest.mark.parametrize("key", list(SOURCE))
def test_invalid_provenance(key: str) -> None:
    with pytest.raises(ValueError):
        Provenance.model_validate(SOURCE | {key: " "})


def test_inconsistent_inputs_refused(tmp_path: Path) -> None:
    for update in (
        {"torque": (2, 0, 0)},
        {"sensitivity": (1,)},
        {"direction": (0, 1, 0)},
    ):
        with pytest.raises(ValueError):
            export_atlas(tmp_path / "bad", [frame(**update)], PROTOCOL)
    assert not (tmp_path / "bad").exists()
