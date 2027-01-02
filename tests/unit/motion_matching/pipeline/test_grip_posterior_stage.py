"""Opt-in grip posterior consumed by the ground-support pipeline (#18292).

Public synthetic swings on the committed full-body spec only.
"""

import argparse
import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.grip_fit import grip_rotation
from src.shared.python.motion_matching.grip_posterior import (
    SwingGripObservation,
    fit_grip_posterior,
    posterior_for_route,
)
from src.shared.python.motion_matching.pipeline import cli, grip_posterior_stage
from src.shared.python.motion_matching.pipeline.constants import SPEC, UPPER_SPEC
from src.shared.python.motion_matching.pipeline.lane import fitted_grip

pytestmark = pytest.mark.unit

LEAD = "Clubface Vector"
NOMINAL_EULER_DEG = [-70.0, -10.0, 5.0]


def _spec():
    return json.loads(SPEC.read_text(encoding="utf-8"))


def _wrist(document):
    joint = next(j for j in document["joints"] if j["child"].endswith(LEAD))
    return np.asarray(joint["child_to_follower"], dtype=float)


def _view(document, *, turn_deg=12.0, offset_m=0.0):
    """Fit synthetic swings whose true grip is turned from the spec's."""
    prior = grip_posterior_stage.lead_grip_prior(document)
    truth = np.eye(4)
    truth[:3, :3] = (
        Rotation.from_euler("x", turn_deg, degrees=True).as_matrix()
        @ Rotation.from_rotvec(prior.mean_rotvec_rad).as_matrix()
    )
    truth[0, 3] = offset_m
    hand = np.tile(np.eye(4), (9, 1, 1))
    hand[:, :3, :3] = Rotation.from_euler(
        "zy", np.column_stack((np.linspace(0, 90, 9), np.linspace(0, 40, 9))), True
    ).as_matrix()
    hand[:, :3, 3] = np.linspace([0.1, 0.9, 0.2], [0.4, 1.4, 0.1], 9)
    swing = SwingGripObservation(
        "s1", "ik_matching", hand, hand @ truth, 0, 0.005, 1e-3
    )
    posterior = fit_grip_posterior([swing, replace(swing, swing_id="s2")], prior=prior)
    return posterior_for_route(posterior, "ik_matching")


def test_lead_prior_is_the_spec_grip_seated_at_the_wrist():
    document = _spec()
    prior = grip_posterior_stage.lead_grip_prior(document)

    rotation = Rotation.from_rotvec(prior.mean_rotvec_rad).as_matrix()
    np.testing.assert_allclose(rotation, _wrist(document)[:3, :3].T, atol=1e-9)
    np.testing.assert_allclose(prior.mean_translation_m, 0.0)


def test_apply_replaces_only_the_lead_wrist_rotation():
    document = _spec()
    before = copy.deepcopy(document)
    view = _view(document)

    out = grip_posterior_stage.apply_grip_posterior(document, view)

    assert document == before
    np.testing.assert_allclose(
        _wrist(out)[:3, :3], view.hand_to_club[:3, :3].T, atol=1e-9
    )
    np.testing.assert_allclose(_wrist(out)[:, 3], _wrist(before)[:, 3])
    assert out["closure"] == before["closure"]
    assert out["bodies"] == before["bodies"]
    record = out["grip_posterior"]
    assert record["evidence"] == "inferred"
    assert record["verification_status"] == "unverified_no_reference"
    assert len(record["parent_spec_canonical_sha256"]) == 64
    assert fitted_grip(out) and not fitted_grip(before)


def test_applied_spec_is_unqualified_and_passes_the_pipeline_validation():
    """The grip changes the upper body, so it cannot claim the qualified one."""
    document = _spec()
    document["upper_body_qualification"] = "qualified upper body"
    upper_base = json.loads(UPPER_SPEC.read_text(encoding="utf-8"))
    args = cli.build_parser().parse_args([])

    out = grip_posterior_stage.apply_grip_posterior(document, _view(document))

    assert "unqualified" in out["upper_body_qualification"]
    cli._validate_scaled_spec(args, out, out, upper_base)
    claimed = out | {"upper_body_qualification": "qualified upper body"}
    with pytest.raises(ValueError, match="Upper-body|upper-body"):
        cli._validate_scaled_spec(args, claimed, claimed, upper_base)


def test_apply_keeps_recorded_grip_angles_consistent():
    document = _spec()
    document["subject"] = {"grip_rotation_deg": {"L": list(NOMINAL_EULER_DEG)}}
    view = _view(document)

    out = grip_posterior_stage.apply_grip_posterior(document, view)

    new_rotation = view.hand_to_club[:3, :3].T
    np.testing.assert_allclose(_wrist(out)[:3, :3], new_rotation, atol=1e-9)
    recorded = grip_rotation(out["subject"]["grip_rotation_deg"]["L"])
    base = grip_rotation(NOMINAL_EULER_DEG).T @ recorded
    np.testing.assert_allclose(_wrist(document)[:3, :3] @ base, new_rotation, atol=1e-9)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"overall_passed": False}, "did not pass"),
        ({"verification_status": "reference_failed"}, "reference"),
        ({"verification_status": "trusted"}, "verification_status"),
    ],
)
def test_apply_fails_closed_on_an_unaccepted_posterior(change, match):
    document = _spec()
    view = replace(_view(document), **change)

    with pytest.raises(ValueError, match=match):
        grip_posterior_stage.apply_grip_posterior(document, view)


def test_apply_rejects_a_grip_that_leaves_the_wrist():
    document = _spec()
    view = _view(document)
    moved = view.hand_to_club.copy()
    moved[0, 3] += 0.02

    with pytest.raises(ValueError, match="wrist"):
        grip_posterior_stage.apply_grip_posterior(
            document, replace(view, hand_to_club=moved)
        )


@pytest.mark.parametrize(
    "subject", [{"handedness": "left"}, {"grip_config": {"lead": {}}}]
)
def test_apply_rejects_documents_it_cannot_keep_consistent(subject):
    document = _spec()
    view = _view(document)
    document["subject"] = subject

    with pytest.raises(ValueError, match="handed|grip_config"):
        grip_posterior_stage.apply_grip_posterior(document, view)


def test_saved_view_round_trips(tmp_path):
    view = _view(_spec())
    path = tmp_path / "grip.json"

    grip_posterior_stage.save_grip_view(view, path)
    loaded = grip_posterior_stage.load_grip_view(path)

    np.testing.assert_allclose(loaded.hand_to_club, view.hand_to_club)
    assert (loaded.route, loaded.overall_passed) == ("ik_matching", True)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="grip posterior file"):
        grip_posterior_stage.load_grip_view(path)


class _Loaded(Exception):
    """Stops ``calibrate_run`` once the spec it will use is known."""


def _loaded_spec(monkeypatch, argv):
    seen = []

    def capture_spec(document, *_args):
        seen.append(document)
        raise _Loaded

    monkeypatch.setattr(
        cli, "_init_pipeline", lambda _args: argparse.Namespace(c3d_path=None)
    )
    monkeypatch.setattr(
        cli, "load_tour_capture", lambda _path: argparse.Namespace(labels=())
    )
    monkeypatch.setattr(cli, "select_markers", capture_spec)
    with pytest.raises(_Loaded):
        cli.calibrate_run(cli.build_parser().parse_args(argv))
    return seen[0]


def test_pipeline_uses_the_posterior_only_when_asked(monkeypatch, tmp_path):
    view = _view(_spec())
    path = tmp_path / "grip.json"
    grip_posterior_stage.save_grip_view(view, path)

    assert _loaded_spec(monkeypatch, []) == _spec()
    applied = _loaded_spec(monkeypatch, ["--grip-posterior", str(path)])

    np.testing.assert_allclose(
        _wrist(applied)[:3, :3], view.hand_to_club[:3, :3].T, atol=1e-9
    )


@pytest.mark.parametrize(
    "rebuild", [["--recalibrate-upper"], ["--anthropometric", "1.8", "80"]]
)
def test_pipeline_rejects_options_that_would_discard_the_grip(
    monkeypatch, tmp_path, rebuild
):
    path = tmp_path / "grip.json"
    grip_posterior_stage.save_grip_view(_view(_spec()), path)

    with pytest.raises(ValueError, match="rebuild"):
        _loaded_spec(monkeypatch, ["--grip-posterior", str(path), *rebuild])
