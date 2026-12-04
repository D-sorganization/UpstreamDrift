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


def _rotation(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array(
        [
            [math.cos(a), -math.sin(a), 0.0],
            [math.sin(a), math.cos(a), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def test_overlay_alignment_recovers_rigid_transform_on_shared_grid() -> None:
    ref_t = np.linspace(0.0, 1.0, 31)
    model_t = np.linspace(0.0, 1.0, 241)
    rot, shift = _rotation(25.0), np.array([0.2, -0.1, 0.05])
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


# Shapes the reviewer probe accepted at head 5d5de484 with RMSE ~2e-16: np.interp
# never validates xp, so a rewound or duplicated axis yields a plausible wrong fit.
_BROKEN_AXES: tuple[tuple[tuple[float, ...], str], ...] = (
    ((0.0, 0.03, 0.01, 0.04), "strictly increasing"),
    ((0.0, 0.01, 0.01, 0.04), "strictly increasing"),
    ((0.0, float("nan"), 0.02, 0.03), "finite"),
    ((0.0, 0.01, 0.02, float("inf")), "finite"),
)


@pytest.mark.parametrize(("times", "reason"), _BROKEN_AXES)
def test_align_overlay_refuses_an_axis_np_interp_cannot_use(
    times: tuple[float, ...], reason: str
) -> None:
    t = np.asarray(times)
    with pytest.raises(ValueError, match=reason):
        epm.align_overlay(t, _linear_markers(t), t, _linear_markers(t))


def test_align_overlay_still_accepts_an_increasing_non_uniform_axis() -> None:
    """The guard binds sample order, never a fixed frame rate."""
    t = np.array([0.0, 0.01, 0.031, 0.08])
    result = epm.align_overlay(t, _linear_markers(t), t, _linear_markers(t))
    assert result["alignment_rmse_m"] < 1e-9


def test_align_overlay_validates_the_model_axis_separately() -> None:
    """A clean reference axis must not vouch for a rewound model axis."""
    ref_t = np.linspace(0.0, 1.0, 11)
    model_t = ref_t.copy()
    model_t[4] = model_t[3]
    with pytest.raises(ValueError, match="model time axis"):
        epm.align_overlay(
            ref_t, _linear_markers(ref_t), model_t, _linear_markers(model_t)
        )


def _stub_render(
    _xml: Path, out: Path, _spec: dict, _coords: object, _dist: float
) -> dict:
    """Preview receipt without a GL context so main() reaches its club gate."""
    out.mkdir(parents=True, exist_ok=True)
    return {"previews": {"front": str(out / "front.png")}, "pose": "stub"}


def test_cli_fails_closed_on_the_uncertified_pinned_club(tmp_path, monkeypatch) -> None:
    pytest.importorskip("mujoco")
    monkeypatch.setattr(epm, "_render", _stub_render)
    assert epm.main(["--tiger-2000", "--output", str(tmp_path)]) == 3
    gate = tmp_path / "tiger_woods" / "club_verification.json"
    assert json.loads(gate.read_text("utf-8"))["authentic"] is False


def test_cli_exits_zero_once_the_club_is_certified(tmp_path, monkeypatch) -> None:
    pytest.importorskip("mujoco")
    real_export = epm.export_tiger_2000

    def _certified(folder: Path, **kwargs: object) -> Path:
        xml = real_export(folder, **kwargs)
        (folder / "club_verification.json").write_text(
            json.dumps({"authentic": True}), "utf-8"
        )
        return xml

    monkeypatch.setattr(epm, "export_tiger_2000", _certified)
    monkeypatch.setattr(epm, "_render", _stub_render)
    assert epm.main(["--tiger-2000", "--output", str(tmp_path)]) == 0


def _write_capture(
    path: Path,
    names: list[str],
    times: np.ndarray,
    model: np.ndarray,
    rot: np.ndarray,
    shift: np.ndarray,
    invalid: str = "",
    model_sha256: str | None = _sha(b"<mujoco/>"),
) -> None:
    """Sidecar whose reference series is a rigid offset of its model series."""
    valid = np.ones((times.size, len(names)), dtype=bool)
    if invalid:
        valid[:, names.index(invalid)] = False
    np.savez(
        path,
        time_s=times,
        target_markers_m=model @ rot.T + shift,
        model_markers_m=model,
        marker_validity=valid,
        manifest_json=json.dumps(
            {"marker_names": names}
            | ({} if model_sha256 is None else {"model_sha256": model_sha256})
        ),
    )


def _pinned_marker_names(limit: int = 7) -> tuple[list[str], np.ndarray]:
    visual = json.loads(epm.tiger_2000_sources(_PIN)["model.visual.json"])
    marks = visual["marker_attachments"]
    names = sorted(n for n, mark in marks.items() if mark["offset_m"])[:limit]
    return names, np.asarray([marks[n]["offset_m"] for n in names], dtype=float)


def test_cli_emits_synced_overlay_transform_and_rmse(tmp_path, monkeypatch) -> None:
    pytest.importorskip("mujoco")
    monkeypatch.setattr(epm, "_render", _stub_render)
    names, base = _pinned_marker_names()
    times = np.arange(13) / 240.0
    model = np.vstack([base, [[0.05, 0.1, 0.2]]])[None] + times[:, None, None] * 0.01
    capture, rot = tmp_path / "capture.npz", _rotation(18.0)
    shift = np.array([0.05, -0.2, 0.1])
    _write_capture(
        capture,
        [*names, "LAnkleOut"],  # LAnkleOut: spec attachment with no published offset
        times,
        model,
        rot,
        shift,
        invalid=names[-1],
        model_sha256=_PIN["model_xml_sha256"],
    )
    code = epm.main(
        ["--tiger-2000", "--output", str(tmp_path), "--overlay-capture", str(capture)]
    )
    record = json.loads(
        (tmp_path / "tiger_woods" / epm.OVERLAY_RECORD).read_text("utf-8")
    )
    grid, transform = (
        np.asarray(record["times_s"]),
        np.asarray(record["model_to_reference"]),
    )
    assert code == 3  # the overlay never masks the club gate
    assert record["status"] == "synced" and record["alignment_rmse_m"] < 1e-9
    assert np.max(np.diff(grid)) <= 1.0 / 60.0 + 1e-12
    assert np.allclose(transform[:3, :3], rot) and np.allclose(transform[:3, 3], shift)
    assert names[-1] not in record["markers"]  # gaps never reach the rigid fit
    assert "LAnkleOut" not in record["markers"]  # unpublished offsets refused
    assert record["model_xml_sha256"] == _PIN["model_xml_sha256"]
    assert record["capture_model_sha256"] == _PIN["model_xml_sha256"]


@pytest.mark.parametrize("model_sha256", ["0" * 64, None])
def test_capture_from_another_model_never_yields_a_synced_record(
    tmp_path, model_sha256
) -> None:
    """Shared marker names do not prove the trajectories came from this model."""
    names, base = _pinned_marker_names(limit=3)
    capture = tmp_path / "foreign.npz"
    _write_capture(
        capture,
        names,
        np.arange(5) / 240.0,
        np.tile(base, (5, 1, 1)),
        _rotation(0.0),
        np.zeros(3),
        model_sha256=model_sha256,
    )
    (tmp_path / "model.xml").write_bytes(b"<mujoco/>")
    spec = {"marker_attachments": {n: {"offset_m": [0.0, 0.0, 0.0]} for n in names}}
    with pytest.raises(epm.Tiger2000Error, match="model_sha256"):
        epm.export_overlay_alignment(tmp_path, spec, capture)
    assert not (tmp_path / epm.OVERLAY_RECORD).exists()


@pytest.mark.parametrize(("times", "reason"), _BROKEN_AXES[:3])
def test_capture_with_a_broken_timebase_never_yields_a_synced_record(
    tmp_path, times: tuple[float, ...], reason: str
) -> None:
    """A matching model hash does not make a rewound axis usable."""
    names, base = _pinned_marker_names(limit=3)
    axis = np.asarray(times)
    capture = tmp_path / "broken_time.npz"
    _write_capture(
        capture,
        names,
        axis,
        np.tile(base, (axis.size, 1, 1)),
        _rotation(0.0),
        np.zeros(3),
    )
    (tmp_path / "model.xml").write_bytes(b"<mujoco/>")
    spec = {"marker_attachments": {n: {"offset_m": [0.0, 0.0, 0.0]} for n in names}}
    with pytest.raises(epm.Tiger2000Error, match=reason):
        epm.export_overlay_alignment(tmp_path, spec, capture)
    assert not (tmp_path / epm.OVERLAY_RECORD).exists()


def test_export_records_no_overlay_claim_without_a_capture(tmp_path) -> None:
    pytest.importorskip("mujoco")
    epm.export_tiger_2000(tmp_path)
    record = json.loads((tmp_path / epm.OVERLAY_RECORD).read_text("utf-8"))
    assert record == {"status": "not_established", "reason": record["reason"]}
    assert record["reason"]


@pytest.mark.parametrize(
    "drop",
    [
        "time_s",
        "target_markers_m",
        "model_markers_m",
        "marker_validity",
        "manifest_json",
    ],
)
def test_malformed_overlay_capture_fails_closed(tmp_path, drop: str) -> None:
    names, base = _pinned_marker_names(limit=3)
    capture = tmp_path / "broken.npz"
    _write_capture(
        capture,
        names,
        np.arange(5) / 240.0,
        np.tile(base, (5, 1, 1)),
        _rotation(0.0),
        np.zeros(3),
    )
    with np.load(capture) as blob:
        keep = {key: blob[key] for key in blob.files if key != drop}
    np.savez(capture, **keep)
    (tmp_path / "model.xml").write_bytes(b"<mujoco/>")
    spec = {"marker_attachments": {n: {"offset_m": [0.0, 0.0, 0.0]} for n in names}}
    with pytest.raises(epm.Tiger2000Error, match=drop):
        epm.export_overlay_alignment(tmp_path, spec, capture)
    assert not (tmp_path / epm.OVERLAY_RECORD).exists()


def test_overlay_capture_needs_three_usable_markers(tmp_path) -> None:
    names, base = _pinned_marker_names(limit=3)
    capture = tmp_path / "gappy.npz"
    _write_capture(
        capture,
        names,
        np.arange(5) / 240.0,
        np.tile(base, (5, 1, 1)),
        _rotation(0.0),
        np.zeros(3),
        invalid=names[-1],
    )
    (tmp_path / "model.xml").write_bytes(b"<mujoco/>")
    spec = {"marker_attachments": {n: {"offset_m": [0.0, 0.0, 0.0]} for n in names}}
    with pytest.raises(epm.Tiger2000Error, match="valid on every"):
        epm.export_overlay_alignment(tmp_path, spec, capture)


def test_cli_requires_tiger_2000_for_an_overlay_capture(tmp_path) -> None:
    with pytest.raises(SystemExit):
        epm._parse_args(
            ["--overlay-capture", "c.npz", "--output", str(tmp_path)], epm.PLAYERS
        )
