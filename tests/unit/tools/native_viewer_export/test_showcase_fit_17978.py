"""The showcase fit producer: capture plus rollout bundle to ``.showcase.npz`` (#17978).

Every input here is synthetic: a generated capture file and a short MuJoCo
rollout from a committed full-body specification.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.shared.python.motion_matching.impact_force import ImpactForce  # noqa: E402
from src.shared.python.motion_matching.same_input import InputBundle  # noqa: E402
from src.shared.python.motion_matching.same_input.reference import (  # noqa: E402
    generate_reference_bundle,
)
from src.shared.python.showcase import side_by_side_cli  # noqa: E402
from src.shared.python.showcase.side_by_side_video import _read_fit  # noqa: E402
from src.tools.native_viewer_export import showcase_fit as sf  # noqa: E402
from tests.unit.motion_capture.test_swinglab_parsers import (  # noqa: E402
    _make_c3d,
    _make_rw3,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[4]
SPEC_SOURCE = (
    ROOT
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
RATE_HZ = 360.0
FRAMES = 36
IMPACT_S = 0.075
IMPACT_FRAME = round(IMPACT_S * RATE_HZ)


def _capture(folder: Path, frames: int = FRAMES, name: str = "swing.c3d") -> Path:
    path = folder / name
    points = np.ones((frames, 1, 3))
    if path.suffix == ".rw3":
        path.write_bytes(_make_rw3(points, ("GRIP",), RATE_HZ).encode())
    else:
        path.write_bytes(_make_c3d(points, ("GRIP",), rate=RATE_HZ))
    return path


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def capture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _capture(tmp_path_factory.mktemp("capture"))


@pytest.fixture(scope="module")
def rollout(capture: Path) -> InputBundle:
    """A 0.1 s computed-torque rollout: the address pose with a slow root turn."""
    source = InputBundle.load(SPEC_SOURCE)
    time_s = np.arange(FRAMES) / RATE_HZ
    track = np.tile(source.q0, (FRAMES, 1))
    yaw = source.coordinate_order.index("HipInputZ")
    track[:, yaw] += 0.3 * np.linspace(0.0, 1.0, FRAMES) ** 2
    return generate_reference_bundle(
        source.spec_bytes,
        time_s,
        track,
        provenance={
            "capture_sha256": _digest(capture),
            "impact_split_time_s": IMPACT_S,
        },
    )


@pytest.fixture(scope="module")
def bundle_path(rollout: InputBundle, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("bundle") / "rollout.npz"
    rollout.save(path)
    return path


@pytest.fixture(scope="module")
def built(capture: Path, bundle_path: Path) -> dict[str, Any]:
    return sf.build_showcase_fit(capture, bundle_path)


def _variant(
    rollout: InputBundle,
    folder: Path,
    provenance: dict[str, Any] | None = None,
    drop: tuple[str, ...] = (),
    **changes: Any,
) -> Path:
    merged = {**rollout.provenance, **(provenance or {})}
    for key in drop:
        merged.pop(key)
    path = folder / "variant.npz"
    replace(rollout, provenance=merged, **changes).save(path)
    return path


def test_round_trip_is_accepted_by_the_video_loader(
    capture: Path, bundle_path: Path, tmp_path: Path
) -> None:
    out = sf.write_showcase_fit(capture, bundle_path, tmp_path / "fit.npz")
    rate, impact, joints, grip, ground = _read_fit(capture, out)
    assert (rate, impact) == (RATE_HZ, IMPACT_FRAME)
    assert joints.shape == (FRAMES, 19, 3)
    assert grip.shape == ground.shape == (IMPACT_FRAME + 1, 6)


def test_default_output_is_the_path_the_video_command_looks_for(
    bundle_path: Path, tmp_path: Path
) -> None:
    source = _capture(tmp_path)
    out = sf.write_showcase_fit(source, bundle_path)
    assert out == Path(f"{source}.showcase.npz")
    assert out.is_file()


def test_rw3_captures_are_accepted(rollout: InputBundle, tmp_path: Path) -> None:
    source = _capture(tmp_path, name="swing.rw3")
    path = _variant(rollout, tmp_path, {"capture_sha256": _digest(source)})
    out = sf.write_showcase_fit(source, path)
    assert _read_fit(source, out)[2].shape == (FRAMES, 19, 3)


def test_points_are_in_the_downrange_z_up_frame(built: dict[str, Any]) -> None:
    joints = built["joints_m"][0]
    head, neck, clubhead = joints[0], joints[1], joints[17]
    ankles, toes = joints[12:14], joints[14:16]
    assert head[2] > neck[2] > 1.2
    assert np.all((ankles[:, 2] > 0.0) & (ankles[:, 2] < 0.2))
    assert np.all(np.abs(toes[:, 2]) < 0.1)
    assert -0.05 < clubhead[2] < 0.2
    np.testing.assert_allclose(clubhead[:2], 0.0, atol=0.1)  # origin at address
    # The lead (left) foot is on the target side, so its X is the larger one.
    assert toes[0, 0] > toes[1, 0]
    # Face-on looks along +Y at a golfer who faces the ball across -Y or +Y.
    assert abs(clubhead[1] - head[1]) > abs(clubhead[0] - head[0])


def test_address_face_target_line_becomes_plus_x(
    bundle_path: Path, rollout: InputBundle
) -> None:
    swing = sf.load_rollout(bundle_path, rollout.provenance["capture_sha256"])
    rotation = sf.showcase_rotation(swing)
    target = sf.address_target_direction(swing)
    np.testing.assert_allclose(rotation @ target, (1.0, 0.0, 0.0), atol=1e-9)
    np.testing.assert_allclose(rotation @ (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_loads_are_the_rollout_model_values_rotated(
    built: dict[str, Any], bundle_path: Path, rollout: InputBundle
) -> None:
    from src.tools.native_viewer_export.overlay import build_overlay_feed

    swing = sf.load_rollout(bundle_path, rollout.provenance["capture_sha256"])
    rotation = sf.showcase_rotation(swing)
    feed, _ = build_overlay_feed(swing, "mujoco", grip=True)
    frame = 18
    state = round(frame / RATE_HZ / rollout.dt_s)
    wrenches = {w.label: w for w in feed.frame_at(state).wrenches}
    ground = built["ground_wrench"][frame]
    np.testing.assert_allclose(
        ground[:3], rotation @ wrenches["contact:grf_net"].force_n
    )
    np.testing.assert_allclose(
        ground[3:], rotation @ wrenches["contact:free_moment_net"].torque_nm
    )
    assert ground[2] > 200.0  # the model golfer stands on the ground
    (analysis,) = feed.grip_analyses([state])
    np.testing.assert_allclose(
        built["grip_wrench"][frame, :3], rotation @ analysis.net_force_n
    )
    grip_point = built["joints_m"][frame, 16]
    np.testing.assert_allclose(
        np.linalg.norm(built["grip_wrench"][frame, 3:]),
        np.linalg.norm(
            analysis.net_wrench_at(
                rotation.T @ grip_point + sf.showcase_origin(swing)
            ).torque_nm
        ),
        rtol=1e-6,
    )


def test_points_are_sampled_at_the_capture_time_not_the_nearest_state(
    built: dict[str, Any], bundle_path: Path, rollout: InputBundle
) -> None:
    from src.tools.native_viewer_export.club_pose import ClubPoseModel

    swing = sf.load_rollout(bundle_path, rollout.provenance["capture_sha256"])
    frame = 19  # 52.78 ms: between states 52 and 53
    position = frame / RATE_HZ / rollout.dt_s
    low, fraction = int(position), position - int(position)
    q = swing.q[low] + fraction * (swing.q[low + 1] - swing.q[low])
    coords = dict(zip(rollout.coordinate_order, map(float, q), strict=True))
    head = ClubPoseModel(rollout.spec_bytes).face_world(coords).centre_m
    expected = sf.showcase_rotation(swing) @ (head - sf.showcase_origin(swing))
    np.testing.assert_allclose(built["joints_m"][frame, 17], expected, atol=1e-9)


def test_unmodelled_quantities_are_withheld_with_a_reason(
    built: dict[str, Any],
) -> None:
    after = slice(IMPACT_FRAME + 1, None)
    assert np.isnan(built["grip_wrench"][after]).all()
    assert np.isnan(built["ground_wrench"][after]).all()
    assert np.isnan(built["joints_m"][:, 18]).all()  # no ball in this rollout
    assert np.isfinite(built["joints_m"][:, :18]).all()
    notes = str(built["withheld"])
    assert "after impact" in notes and "ball" in notes


def test_units_frame_and_sources_are_declared(built: dict[str, Any]) -> None:
    assert str(built["joints_units"]) == "m"
    assert str(built["grip_wrench_units"]) == "N, N*m"
    assert str(built["ground_wrench_units"]) == "N, N*m"
    assert str(built["world_frame"]) == "+X downrange, +Z up"
    assert "not measured" in str(built["loads_source"])


def _contact(t_start_s: float) -> dict[str, Any]:
    return ImpactForce(
        frame="Clubhead",
        point_in_frame=np.zeros(3),
        axis_in_frame=np.array([1.0, 0.0, 0.0]),
        t_start_s=t_start_s,
        ball_centre_m=np.array([0.1, -0.7, 0.02]),
        force_world=np.array([0.0, -5000.0, 0.0]),
        scheduled=True,
    ).to_record()


def test_impact_is_the_last_sample_before_the_ball_contact(
    capture: Path, rollout: InputBundle, tmp_path: Path
) -> None:
    contact_s = 0.0625
    path = _variant(rollout, tmp_path, {"ball_impact": _contact(contact_s)})
    fit = sf.build_showcase_fit(capture, path)
    impact = fit["impact_frame"].item()
    assert impact / RATE_HZ <= contact_s - rollout.dt_s < (impact + 1) / RATE_HZ
    ball = fit["joints_m"][:, 18]
    assert np.isfinite(ball[: impact + 1]).all()
    assert np.isnan(ball[impact + 1 :]).all()
    assert np.ptp(ball[: impact + 1], axis=0).max() == 0.0


def test_impact_frame_may_be_supplied_only_when_none_is_recorded(
    capture: Path, rollout: InputBundle, bundle_path: Path, tmp_path: Path
) -> None:
    bare = _variant(rollout, tmp_path, drop=("impact_split_time_s",))
    with pytest.raises(sf.ShowcaseFitError, match="--impact-frame"):
        sf.build_showcase_fit(capture, bare)
    assert sf.build_showcase_fit(capture, bare, impact_frame=20)["impact_frame"] == 20
    with pytest.raises(sf.ShowcaseFitError, match="already records"):
        sf.build_showcase_fit(capture, bundle_path, impact_frame=20)
    with pytest.raises(sf.ShowcaseFitError, match="outside"):
        sf.build_showcase_fit(capture, bare, impact_frame=FRAMES)


Change = Callable[[InputBundle, Path], Path]


def _kinematic(rollout: InputBundle, folder: Path) -> Path:
    efforts = np.zeros_like(rollout.efforts)
    return _variant(rollout, folder, efforts=efforts)


def _airborne(rollout: InputBundle, folder: Path) -> Path:
    q = rollout.reference_q.copy()
    q[:, rollout.coordinate_order.index("TranslationInputZ")] += 1.0
    return _variant(rollout, folder, reference_q=q, q0=q[0])


def _prov(**values: Any) -> Change:
    return lambda rollout, folder: _variant(rollout, folder, values)


@pytest.mark.parametrize(
    "change, reason",
    [
        (_prov(capture_sha256="0" * 64), "different capture"),
        (
            lambda r, f: _variant(r, f, drop=("capture_sha256",)),
            "capture_sha256",
        ),
        (_prov(replay_mode="inverse_dynamics"), "inverse_dynamics"),
        (_prov(replay_mode="something_new"), "something_new"),
        (
            _prov(kinetic_match={"verdict": "implausible", "reasons": ["pelvis"]}),
            "implausible.*pelvis",
        ),
        (_prov(lead_in={"steps": 3}), "lead-in"),
        (
            lambda r, f: _variant(r, f, target_time_s=None, target_q=None),
            "target_time_s",
        ),
        (_kinematic, "efforts are all zero"),
        (_airborne, "no loaded ground contact at capture frame 0"),
    ],
)
def test_unfit_bundles_stop_the_run(
    capture: Path,
    rollout: InputBundle,
    tmp_path: Path,
    change: Change,
    reason: str,
) -> None:
    out = tmp_path / "fit.npz"
    out.write_bytes(b"previous")
    with pytest.raises(sf.ShowcaseFitError, match=reason):
        sf.write_showcase_fit(capture, change(rollout, tmp_path), out)
    assert out.read_bytes() == b"previous"


def test_a_rollout_shorter_than_the_capture_is_refused(
    rollout: InputBundle, tmp_path: Path
) -> None:
    source = _capture(tmp_path, frames=FRAMES + 12)
    path = _variant(rollout, tmp_path, {"capture_sha256": _digest(source)})
    with pytest.raises(sf.ShowcaseFitError, match="does not cover"):
        sf.build_showcase_fit(source, path)


def test_an_unsolved_grip_is_refused_not_zeroed(
    capture: Path, bundle_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )

    def fail(*_: object, **__: object) -> None:
        raise ArithmeticError("singular weld")

    monkeypatch.setattr(MujocoOverlaySource, "grip_analysis", fail)
    with pytest.raises(sf.ShowcaseFitError, match="grip.*singular weld"):
        sf.build_showcase_fit(capture, bundle_path)


def test_non_finite_model_output_is_refused(
    capture: Path, bundle_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sf, "_head_point", lambda *_: np.full(3, np.nan))
    with pytest.raises(sf.ShowcaseFitError, match="non-finite"):
        sf.build_showcase_fit(capture, bundle_path)


def test_missing_model_points_are_refused(
    capture: Path, bundle_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sf.JOINT_ANCHORS, "neck", ("NoSuchJoint",))
    with pytest.raises(sf.ShowcaseFitError, match="NoSuchJoint"):
        sf.build_showcase_fit(capture, bundle_path)


def test_command_line_reports_refusals_without_a_traceback(
    capture: Path, bundle_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "fit.npz"
    assert sf.main([str(capture), str(bundle_path), "--out", str(out)]) == 0
    other = _capture(tmp_path, frames=FRAMES - 1)
    assert sf.main([str(other), str(bundle_path), "--out", str(out)]) == 4
    assert "[showcase-fit]" in capsys.readouterr().err
    assert sf.main([str(capture), str(tmp_path / "missing.npz")]) == 4


def test_producer_output_renders_with_the_video_command(
    bundle_path: Path, tmp_path: Path
) -> None:
    source = _capture(tmp_path)
    assert sf.main([str(source), str(bundle_path)]) == 0
    layout = side_by_side_cli.build_showcase_layout(1280, 720)
    output = tmp_path / "clip.mp4"
    code = side_by_side_cli.main(
        [str(source), str(output), "--width", str(layout.width), "--height", "720"]
    )
    assert code == 0
    assert output.stat().st_size > 0
