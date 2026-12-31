"""Synthetic-only checks for the wrist identifiability report (#18294)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.estimation import wrist_identifiability as wi

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def markerless() -> wi.Report:
    return wi.build_report(wi.generate_truth(n_frames=5, seed=1))


def test_truth_is_seeded_and_model_is_mismatched() -> None:
    a, b = (wi.generate_truth(n_frames=4, seed=3) for _ in range(2))
    np.testing.assert_array_equal(a.pixels, b.pixels)
    nominal = wi.generate_truth(n_frames=4, seed=3, mismatch=False)
    assert np.abs(a.pixels - nominal.pixels).max() > 1.0
    assert np.abs(a.angles - nominal.angles).max() > 0.0  # stiffness deflection


def test_nominal_noiseless_truth_is_reproduced_by_fit_model() -> None:
    truth = wi.generate_truth(n_frames=3, seed=0, mismatch=False)
    for k in range(3):
        r = wi.residual(truth.angles[k], truth, k)
        np.testing.assert_allclose(r, 0.0, atol=1e-6)


def test_noise_is_time_correlated() -> None:
    x = wi.ar1_noise(np.random.default_rng(0), (4000, 1), sigma=2.0, rho=0.8)
    assert np.std(x) == pytest.approx(2.0, rel=0.1)
    assert np.corrcoef(x[1:, 0], x[:-1, 0])[0, 1] == pytest.approx(0.8, abs=0.05)


def test_report_labels_every_channel_and_states_frames(markerless: wi.Report) -> None:
    text = markerless.to_markdown()
    assert "lead_flex" in text and "YZX" in text and "synthetic" in text.lower()
    assert tuple(c.name for c in markerless.channels) == wi.CHANNELS
    assert {c.label for c in markerless.channels} <= set(wi.LABELS)


def test_markerless_closed_chain_has_one_null_direction_per_hand(
    markerless: wi.Report,
) -> None:
    assert markerless.kinematic_nullity == 2
    assert any(c.label != "measured" for c in markerless.channels)


def test_marked_styloids_remove_null_space_and_measure_pronation() -> None:
    report = wi.build_report(wi.generate_truth(n_frames=5, seed=1, styloids=True))
    assert report.kinematic_nullity == 0
    labels = {c.name: c.label for c in report.channels}
    assert labels["lead_pro"] == labels["trail_pro"] == "measured"


def test_label_rules_and_frame_count_contract() -> None:
    with pytest.raises(ValueError):
        wi.generate_truth(n_frames=1)
    kwargs = {"prior_std": 0.3, "limit_std": 0.8}
    assert wi.classify(data_std=0.1, at_limit=False, **kwargs) == "measured"
    assert wi.classify(data_std=np.inf, at_limit=False, **kwargs) == "prior-dominated"
    assert wi.classify(data_std=0.1, at_limit=True, **kwargs) == "limit-determined"
    assert (
        wi.classify(data_std=np.inf, at_limit=False, prior_std=0.9, limit_std=0.3)
        == "limit-determined"
    )


def test_wrench_split_is_ambiguous_but_net_wrench_is_fixed() -> None:
    lead, trail = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.08, 0.0])
    load = wi.hand_load_ambiguity(lead, trail, np.array([0, 0, 50.0, 0, 0, 0]))
    assert load.nullity == 6
    assert load.half_range["lead_fz"] > 100.0
    assert load.half_range["lead_fz"] == pytest.approx(load.half_range["trail_fz"])
    with pytest.raises(ValueError, match="capacity"):
        wi.hand_load_ambiguity(lead, trail, np.array([0, 0, 5000.0, 0, 0, 0]))
