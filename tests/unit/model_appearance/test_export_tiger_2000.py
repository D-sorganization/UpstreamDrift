"""Tiger Woods 2000 export contracts (#16082 PR-B1, panel th_f5086f9eb4f5).

The Tiger 2000 export must ship the exact hash-pinned model from
``assets/player_models/player-models.zip`` (never a tour-average sized
candidate), certify the driver from compiled MuJoCo inertia rather than
metadata, and align mocap/reference overlays on one >= 60 fps grid.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts import export_player_models as epm

pytestmark = pytest.mark.unit

_GATES = json.loads(Path(epm.TIGER_2000_GATES).read_text(encoding="utf-8"))
_PIN = _GATES["pinned_reference"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "extra",
    [
        ["--base-spec", "tour_average.json"],
        ["--cap-style", "baseball_cap"],
        ["--render-existing"],
        ["--player", "ben_hogan"],
    ],
)
def test_cli_forbids_any_fallback_with_tiger_2000(extra: list[str], tmp_path) -> None:
    with pytest.raises(SystemExit):
        epm._parse_args(
            ["--tiger-2000", "--output", str(tmp_path), *extra], epm.PLAYERS
        )


def test_export_api_rejects_tour_average_base_spec(tmp_path) -> None:
    with pytest.raises(epm.Tiger2000Error, match="tour-average"):
        epm.export_tiger_2000(tmp_path, base_spec=tmp_path / "tour_average.json")


def test_export_writes_exact_pinned_bytes_without_building_a_candidate(
    tmp_path, monkeypatch
) -> None:
    from src.shared.python.model_appearance import player_models

    def _forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("sized/tour-average candidate must never be built")

    monkeypatch.setattr(player_models, "build_player_spec", _forbidden)
    monkeypatch.setattr(player_models, "export_player", _forbidden)
    xml = epm.export_tiger_2000(tmp_path)
    assert _sha(xml.read_bytes()) == _PIN["model_xml_sha256"]
    visual = (tmp_path / "model.visual.json").read_bytes()
    assert _sha(visual) == _PIN["model_visual_sha256"]
    spec = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert spec == {k: v for k, v in json.loads(visual).items() if k != "appearance"}


def test_tampered_pin_is_rejected() -> None:
    bad = dict(_PIN, model_xml_sha256="0" * 64)
    with pytest.raises(epm.Tiger2000Error, match="sha256"):
        epm.tiger_2000_sources(bad)


def test_club_is_measured_from_compiled_mujoco_not_metadata() -> None:
    pytest.importorskip("mujoco")
    xml = epm.tiger_2000_sources(_PIN)["model.xml"]
    club = epm.measure_club(xml)
    inertia = np.asarray(club["inertia_about_com_kg_m2"])
    assert club["mass_kg"] == pytest.approx(1.3468, abs=1e-3)
    assert np.allclose(inertia, inertia.T, atol=1e-12)
    eig = np.linalg.eigvalsh(inertia)
    assert eig.min() > 0.0 and eig.max() <= eig.sum() - eig.max() + 1e-12
    assert len(club["com_club_frame_m"]) == 3
    assert club["shaft_linear_density_kg_m"] == pytest.approx(0.0728, abs=5e-4)


def test_pinned_club_is_not_certified_as_authentic_975d(tmp_path) -> None:
    pytest.importorskip("mujoco")
    epm.export_tiger_2000(tmp_path)
    report = json.loads((tmp_path / "club_verification.json").read_text("utf-8"))
    assert report["authentic"] is False
    failed = {f["check"] for f in report["failures"]}
    assert {"length_m", "metadata_mass_kg", "shaft_steel_density"} <= failed
    assert report["driver"]["head"]["model"] == "Titleist Titanium 975D"


def test_verifier_certifies_a_club_matching_the_975d_spec() -> None:
    spec = epm.load_driver_spec()
    shaft = spec["shaft"]
    club = {
        "mass_kg": 0.34,
        "shaft_linear_density_kg_m": shaft["raw_mass_kg"] / shaft["raw_length_m"],
        "inertia_about_com_kg_m2": np.diag([0.08, 0.08, 0.001]).tolist(),
    }
    meta = {"length_m": spec["length_m"], "total_mass_kg": 0.34}
    assert epm.verify_driver(club, meta, spec) == []


def _linear_markers(t: np.ndarray) -> np.ndarray:
    base = np.array([[0.0, 0.0, 1.0], [0.3, 0.1, 1.2], [0.1, 0.4, 0.9]])
    vel = np.array([[0.5, 0.0, 0.0], [0.0, 0.4, 0.1], [0.2, 0.2, -0.3]])
    return base[None] + t[:, None, None] * vel[None]


def test_overlay_alignment_recovers_rigid_transform_on_shared_grid() -> None:
    ref_t = np.linspace(0.0, 1.0, 31)
    model_t = np.linspace(0.0, 1.0, 241)
    ang = math.radians(25.0)
    rot = np.array(
        [
            [math.cos(ang), -math.sin(ang), 0],
            [math.sin(ang), math.cos(ang), 0],
            [0, 0, 1],
        ]
    )
    shift = np.array([0.2, -0.1, 0.05])
    ref = _linear_markers(ref_t) @ rot.T + shift
    result = epm.align_overlay(ref_t, ref, model_t, _linear_markers(model_t))
    grid = np.asarray(result["times_s"])
    assert np.max(np.diff(grid)) <= 1.0 / 60.0 + 1e-12
    assert result["alignment_rmse_m"] <= 1e-9
    assert np.allclose(np.asarray(result["model_to_reference"])[:3, :3], rot)
    assert len(result["per_sample_rmse_m"]) == grid.size


def test_overlay_alignment_contracts() -> None:
    t = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match="1/60"):
        epm.align_overlay(t, _linear_markers(t), t, _linear_markers(t), dt_s=0.05)
    with pytest.raises(ValueError, match="overlap"):
        epm.align_overlay(t, _linear_markers(t), t + 5.0, _linear_markers(t))
