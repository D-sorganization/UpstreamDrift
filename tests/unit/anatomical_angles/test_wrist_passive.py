"""Sourced wrist limit envelope, passive tissue torque and sensitivity labels (#18297)."""

from __future__ import annotations

import math
from dataclasses import MISSING, fields, replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.shared.python.anatomical_angles.wrist_passive import (
    AXES,
    PassiveWristParams,
    SourceTag,
    WristLimitEnvelope,
    audit_envelope_violations,
    classify_sensitivity,
    engineering_envelope,
    passive_wrist_torque,
    run_sensitivity_sweep,
    sweep_envelope_limits,
    sweep_passive_params,
)
from src.shared.python.anatomical_angles.wrist_rom import (
    COUPLED_ONSET_Q,
    COUPLING_COEFFICIENT,
    FREE_LIMITS_DEG,
    HARD_LIMITS_DEG,
    LIMIT_SOURCE,
    coupled_ellipse,
)

pytestmark = pytest.mark.unit
Array = NDArray[np.float64]
SYNTHETIC = SourceTag("caller_supplied", "synthetic test parameter, not a measured law")
ENVELOPE = engineering_envelope()


def _params(
    k: tuple[float, float, float] = (10.0, 6.0, 8.0),
    kc: float = 4.0,
    b: tuple[float, float, float] = (0.5, 0.3, 0.4),
) -> PassiveWristParams:
    return PassiveWristParams(k, kc, b, SYNTHETIC)


def _raw(
    angles: Array,
    p: PassiveWristParams,
    rates: Array | None = None,
    envelope: WristLimitEnvelope | None = None,
) -> Array:
    zero = np.zeros_like(angles) if rates is None else rates
    return passive_wrist_torque(angles, zero, envelope=envelope or ENVELOPE, params=p)


def _tau(
    deg: Array, p: PassiveWristParams, envelope: WristLimitEnvelope | None = None
) -> Array:
    return _raw(np.deg2rad(deg), p, None, envelope)


def _sweep(
    deg: Array, variants: list[tuple[WristLimitEnvelope, PassiveWristParams]]
) -> dict[str, tuple[float, ...]]:
    rows = [_tau(deg, p, env) for env, p in variants]
    return {
        f"{axis}_nm": tuple(float(np.max(np.abs(r[:, i]))) for r in rows)
        for i, axis in enumerate(AXES)
    }


def test_every_limit_carries_its_engineering_source() -> None:
    labelled = ENVELOPE.labelled_limits()
    rows = (
        ("flexion", -70.0, 80.0, -55.0, 65.0),
        ("radial_deviation", -35.0, 20.0, -28.0, 15.0),
        ("pronation", -85.0, 80.0, -70.0, 65.0),
    )
    edges = ("hard_low", "hard_high", "free_low", "free_high")
    expected = {
        f"{axis}.{edge}": value
        for axis, *values in rows
        for edge, value in zip(edges, values, strict=True)
    }
    expected["flexion_deviation.coupling"] = COUPLING_COEFFICIENT
    expected["flexion_deviation.onset_q"] = COUPLED_ONSET_Q
    assert {name: value for name, value, _, _ in labelled} == pytest.approx(expected)
    assert {unit for _, _, unit, _ in labelled} == {"deg", "1"}
    assert all(
        source == SourceTag("engineering_default", LIMIT_SOURCE)
        for *_, source in labelled
    )
    for args in (("engineering_default", " "), ("invented_kind", "x")):
        with pytest.raises(ValueError):
            SourceTag(*args)  # type: ignore[arg-type]


def test_envelope_and_parameters_fail_closed() -> None:
    for change in (
        {"hard_deg": ((80.0, -70.0), (-35.0, 20.0), (-85.0, 80.0))},
        {"free_deg": ((-75.0, 65.0), (-28.0, 15.0), (-70.0, 65.0))},
        {"hard_deg": HARD_LIMITS_DEG[:2]},
        {"coupling": 2.0},
        {"onset_q": 1.0},
        {"free_deg": ((math.nan, 65.0),) + FREE_LIMITS_DEG[1:]},
    ):
        with pytest.raises(ValueError):
            replace(ENVELOPE, **change)  # type: ignore[arg-type]
    for args in (
        ((1.0, -2.0, 3.0), 1.0, (0.1, 0.1, 0.1), SYNTHETIC),
        ((1.0, 2.0), 1.0, (0.1, 0.1, 0.1), SYNTHETIC),
        ((1.0, 2.0, 3.0), math.nan, (0.1, 0.1, 0.1), SYNTHETIC),
        ((1.0, 2.0, 3.0), 1.0, (0.1, 0.1, math.inf), SYNTHETIC),
    ):
        with pytest.raises(ValueError):
            PassiveWristParams(*args)  # type: ignore[arg-type]
    assert all(f.default is MISSING for f in fields(PassiveWristParams))


def test_axis_torque_is_zero_inside_free_cubic_to_hard_bound_and_restores() -> None:
    p = _params(kc=0.0)
    inside = np.array([[0.0, 0.0, 0.0], [40.0, 5.0, 50.0], [-30.0, -5.0, -40.0]])
    assert not _tau(inside, p).any()
    for axis, hard in enumerate(HARD_LIMITS_DEG):
        for angle, sign in ((hard[1], -1.0), (hard[0], 1.0)):
            deg = np.zeros((1, 3))
            deg[0, axis] = angle
            expected = np.zeros(3)
            expected[axis] = sign * p.axis_stiffness_nm[axis]
            np.testing.assert_allclose(_tau(deg, p)[0], expected, atol=1e-12)
    hs = np.array([1.0, 0.5, 0.25, 0.125])
    tau = _tau(np.c_[65.0 + hs, 0 * hs, 0 * hs], p)[:, 0]
    np.testing.assert_allclose(
        tau, -p.axis_stiffness_nm[0] * (hs / 15.0) ** 3, rtol=1e-12
    )
    beyond = _tau(np.array([[85.0, 0.0, 0.0]]), p)[0, 0]
    assert beyond == pytest.approx(-p.axis_stiffness_nm[0] * (20.0 / 15.0) ** 3)


def test_coupled_torque_restores_beyond_tilted_ellipse_only() -> None:
    p = _params((0.0, 0.0, 0.0), kc=4.0)
    angles = np.array([[56.0, 14.0, 0.0], [56.0, -24.5, 0.0], [40.0, 5.0, 0.0]])
    tau = _tau(angles, p)
    q, grad = coupled_ellipse(np.deg2rad(angles))
    s = np.maximum(0.0, (q - COUPLED_ONSET_Q) / (1.0 - COUPLED_ONSET_Q))
    np.testing.assert_allclose(
        tau, -p.coupled_stiffness_nm * (s**3)[:, None] * grad, rtol=1e-12
    )
    assert tau[0, 0] < 0.0 and tau[0, 1] < 0.0 and tau[0, 2] == 0.0
    assert not tau[1:].any()
    for axis, step in enumerate(np.eye(3) * 1e-6):
        plus, _ = coupled_ellipse(np.deg2rad(angles) + step)
        minus, _ = coupled_ellipse(np.deg2rad(angles) - step)
        np.testing.assert_allclose(
            grad[:, axis], (plus - minus) / 2e-6, rtol=1e-5, atol=1e-7
        )


def test_damping_is_viscous_and_elastic_work_is_negative() -> None:
    p, rates = _params(), np.array([[1.0, -2.0, 0.5]])
    np.testing.assert_allclose(
        _raw(np.zeros((1, 3)), p, rates)[0], -np.asarray(p.damping_nm_s_rad) * rates[0]
    )
    angles = np.deg2rad([[75.0, 12.0, 70.0]])
    tau = _raw(angles, p)[0]
    assert float(tau @ angles[0]) < 0.0  # restoring: negative passive work


def test_envelope_requires_free_intervals_to_straddle_neutral() -> None:
    for free in (
        ((5.0, 65.0), (-28.0, 15.0), (-70.0, 65.0)),
        ((-55.0, 0.0), (-28.0, 15.0), (-70.0, 65.0)),
        ((-55.0, 65.0), (0.0, 15.0), (-70.0, 65.0)),
        ((-55.0, 65.0), (-28.0, 15.0), (-70.0, -5.0)),
    ):
        with pytest.raises(ValueError):
            replace(ENVELOPE, free_deg=free)
    straddling = replace(ENVELOPE, free_deg=((-5.0, 5.0),) * 3)
    assert all(low < 0.0 < high for low, high in straddling.free_deg)


def test_coupled_ellipse_rejects_invalid_envelope_overrides() -> None:
    angles = np.deg2rad(np.array([[10.0, 5.0, 0.0]]))
    for kwargs in (
        {"hard_deg": ((-70.0, 80.0), (-35.0, 20.0))},
        {"hard_deg": ((5.0, 80.0), (-35.0, 20.0), (-85.0, 80.0))},
        {"hard_deg": HARD_LIMITS_DEG, "coupling": math.nan},
        {"hard_deg": HARD_LIMITS_DEG, "coupling": 2.0},
    ):
        with pytest.raises(ValueError):
            coupled_ellipse(angles, **kwargs)  # type: ignore[arg-type]


def test_coupled_torque_uses_envelope_hard_limits_and_coupling() -> None:
    angles = np.array([[56.0, 14.0, 0.0]])
    p = _params((0.0, 0.0, 0.0), kc=4.0, b=(0.0, 0.0, 0.0))
    default = _tau(angles, p)
    assert default[0, 0] < 0.0 and default[0, 1] < 0.0
    widened = replace(
        ENVELOPE, hard_deg=((-120.0, 120.0), (-80.0, 80.0), (-120.0, 120.0))
    )
    assert not _tau(angles, p, widened).any()
    uncoupled = replace(ENVELOPE, coupling=0.0)
    assert not np.allclose(_tau(angles, p, uncoupled), default)
    for env in (ENVELOPE, widened, uncoupled):
        q, grad = coupled_ellipse(
            np.deg2rad(angles), hard_deg=env.hard_deg, coupling=env.coupling
        )
        s = np.maximum(0.0, (q - env.onset_q) / (1.0 - env.onset_q))
        np.testing.assert_allclose(
            _tau(angles, p, env),
            -p.coupled_stiffness_nm * (s**3)[:, None] * grad,
            rtol=1e-12,
        )
    q_default, grad_default = coupled_ellipse(np.deg2rad(angles))
    q_explicit, grad_explicit = coupled_ellipse(
        np.deg2rad(angles),
        hard_deg=HARD_LIMITS_DEG,
        coupling=COUPLING_COEFFICIENT,
    )
    np.testing.assert_array_equal(q_default, q_explicit)
    np.testing.assert_array_equal(grad_default, grad_explicit)


def test_sensitivity_labels_coupled_limit_and_coupling_sweeps() -> None:
    p = _params((0.0, 0.0, 0.0), kc=4.0, b=(0.0, 0.0, 0.0))
    angles = np.array([[56.0, 14.0, 0.0]])
    coupling = [(replace(ENVELOPE, coupling=c), p) for c in (0.0, COUPLING_COEFFICIENT)]
    labels = classify_sensitivity(_sweep(angles, coupling), rtol=1e-6, atol=1e-9)
    assert labels["flexion_nm"] == "limit_determined"
    assert labels["radial_deviation_nm"] == "limit_determined"
    assert labels["pronation_nm"] == "limit_independent"
    widened = replace(
        ENVELOPE, hard_deg=((-120.0, 120.0), (-80.0, 80.0), (-120.0, 120.0))
    )
    labels = classify_sensitivity(
        _sweep(angles, [(ENVELOPE, p), (widened, p)]), rtol=1e-6, atol=1e-9
    )
    assert labels["flexion_nm"] == "limit_determined"
    assert labels["radial_deviation_nm"] == "limit_determined"
    assert labels["pronation_nm"] == "limit_independent"


def test_sensitivity_labels_stiffness_and_limit_dependence() -> None:
    labels = classify_sensitivity(
        {"depends": (1.0, 1.2, 1.5), "same": (2.0, 2.0, 2.0)}, rtol=1e-3, atol=1e-9
    )
    assert labels == {"depends": "limit_determined", "same": "limit_independent"}
    stiffness = [(ENVELOPE, _params((k, 6.0, 8.0), kc=0.0)) for k in (8.0, 10.0, 12.0)]
    sweep = _sweep(np.array([[75.0, 0.0, 0.0]]), stiffness)
    labels = classify_sensitivity(sweep, rtol=1e-6, atol=1e-9)
    assert labels["flexion_nm"] == "limit_determined"
    assert (
        labels["radial_deviation_nm"] == labels["pronation_nm"] == "limit_independent"
    )
    widened = replace(ENVELOPE, hard_deg=((-70.0, 85.0), (-35.0, 20.0), (-85.0, 80.0)))
    limits = _sweep(
        np.array([[80.0, 0.0, 0.0]]),
        [(ENVELOPE, _params(kc=0.0)), (widened, _params(kc=0.0))],
    )
    assert (
        classify_sensitivity(limits, rtol=1e-6, atol=1e-9)["flexion_nm"]
        == "limit_determined"
    )


def test_invalid_inputs_fail_closed() -> None:
    z = np.zeros((1, 3))
    for sweep, rtol, atol in (
        ({}, 0.0, 0.0),
        ({"x": (1.0,)}, 0.0, 0.0),
        ({"x": (1.0, math.nan)}, 0.0, 0.0),
        ({"x": (1.0, 2.0)}, -1.0, 0.0),
    ):
        with pytest.raises(ValueError):
            classify_sensitivity(sweep, rtol=rtol, atol=atol)
    for angles, rates in (
        (np.zeros((2, 2)), np.zeros((2, 2))),
        (np.zeros((2, 3)), np.zeros((3, 3))),
        (np.full((1, 3), math.nan), z),
        (np.full((1, 3), 3.5), z),
        (np.ma.array(np.zeros((1, 3)), mask=[[False, True, False]]), z),
        (np.ones((1, 3), dtype=bool), z),
    ):
        with pytest.raises(ValueError):
            passive_wrist_torque(angles, rates, envelope=ENVELOPE, params=_params())


def test_audit_envelope_violations_flags_axis_and_coupled_without_clipping() -> None:
    deg = np.array(
        [
            [10.0, 5.0, 0.0],  # in envelope
            [85.0, 0.0, 0.0],  # +5 deg flexion hard-axis excess
            [0.0, 25.0, 0.0],  # +5 deg radial deviation (e.g. sign/frame error)
            [56.0, 14.0, 0.0],  # inside box, coupled ellipse q > 1
        ]
    )
    angles = np.deg2rad(deg)
    snapshot = angles.copy()
    report = audit_envelope_violations(angles, envelope=ENVELOPE)
    np.testing.assert_array_equal(angles, snapshot)
    assert report.any_violation is True
    assert report.violation_count == 3
    assert report.out_of_envelope_indices == (1, 2, 3)
    assert report.axis_violation_counts == (1, 1, 0)
    assert report.coupled_violation_count >= 1
    assert report.max_axis_excess_deg[0] == pytest.approx(5.0, rel=1e-9)
    assert report.max_axis_excess_deg[1] == pytest.approx(5.0, rel=1e-9)
    assert report.max_axis_excess_deg[2] == 0.0
    assert report.max_q > 1.0

    clean = audit_envelope_violations(np.deg2rad([[0.0, 0.0, 0.0]]), envelope=ENVELOPE)
    assert clean.any_violation is False
    assert clean.violation_count == 0
    assert clean.out_of_envelope_indices == ()
    assert clean.axis_violation_counts == (0, 0, 0)
    assert clean.max_axis_excess_deg == (0.0, 0.0, 0.0)


def test_sweep_envelope_limits_labels_and_carries_sources() -> None:
    alt_tag = SourceTag("caller_supplied", "synthetic widened envelope")
    widened = replace(
        ENVELOPE,
        hard_deg=((-90.0, 100.0), (-50.0, 40.0), (-100.0, 100.0)),
        source=alt_tag,
    )
    p = _params(k=(10.0, 6.0, 8.0), kc=4.0, b=(0.0, 0.0, 0.0))
    angles = np.deg2rad([[68.0, 4.0, 0.0]])
    rates = np.zeros_like(angles)
    report = sweep_envelope_limits(
        angles,
        rates,
        envelopes=(ENVELOPE, widened),
        params=p,
        rtol=1e-6,
        atol=1e-9,
        variant_labels=("default", "widened"),
    )
    assert report.sweep_kind == "envelope_limits"
    assert report.variant_labels == ("default", "widened")
    assert report.envelope_sources == (ENVELOPE.source, alt_tag)
    assert report.param_sources == (SYNTHETIC,)
    labels = report.labels()
    assert labels["flexion_nm"] == "limit_determined"
    assert labels["radial_deviation_nm"] == "limit_determined"
    assert labels["pronation_nm"] == "limit_independent"
    assert labels["total_nm"] == "limit_determined"
    assert report.any_out_of_envelope is False
    for res in report.results.values():
        assert res.envelope_sources == (ENVELOPE.source, alt_tag)
        assert res.param_sources == (SYNTHETIC,)
        assert len(res.values) == 2
        assert res.spread == pytest.approx(res.max_value - res.min_value)


def test_sweep_passive_params_stiffness_and_damping_carry_sources() -> None:
    tag_a = SourceTag("caller_supplied", "synthetic damping A")
    tag_b = SourceTag("caller_supplied", "synthetic damping B")
    p_a = PassiveWristParams((0.0, 0.0, 0.0), 0.0, (0.2, 0.0, 0.0), tag_a)
    p_b = PassiveWristParams((0.0, 0.0, 0.0), 0.0, (0.8, 0.0, 0.0), tag_b)
    angles = np.zeros((1, 3))
    rates = np.array([[2.0, 1.0, 0.5]])
    damp = sweep_passive_params(
        angles, rates, envelope=ENVELOPE, params_list=(p_a, p_b), rtol=1e-6, atol=1e-9
    )
    assert damp.sweep_kind == "stiffness_damping"
    assert damp.envelope_sources == (ENVELOPE.source,)
    assert damp.param_sources == (tag_a, tag_b)
    assert damp.labels()["flexion_nm"] == "limit_determined"
    assert damp.labels()["radial_deviation_nm"] == "limit_independent"
    assert damp.labels()["pronation_nm"] == "limit_independent"
    assert damp.labels()["total_nm"] == "limit_determined"
    assert damp.results["flexion_nm"].values == pytest.approx((0.4, 1.6))

    k_a = PassiveWristParams((5.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), tag_a)
    k_b = PassiveWristParams((15.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), tag_b)
    stiff = sweep_passive_params(
        np.deg2rad([[75.0, 0.0, 0.0]]),
        np.zeros((1, 3)),
        envelope=ENVELOPE,
        params_list=(k_a, k_b),
        rtol=1e-6,
        atol=1e-9,
    )
    assert stiff.labels()["flexion_nm"] == "limit_determined"
    assert stiff.labels()["pronation_nm"] == "limit_independent"


def test_sweep_flags_out_of_envelope_errors_without_clipping() -> None:
    p = _params(k=(10.0, 6.0, 8.0), kc=0.0, b=(0.0, 0.0, 0.0))
    angles = np.deg2rad([[85.0, 0.0, 0.0]])  # 5 deg beyond hard flexion bound
    snapshot = angles.copy()
    report = run_sensitivity_sweep(
        angles,
        np.zeros_like(angles),
        envelopes=(ENVELOPE, ENVELOPE),
        params_list=(p, replace(p, axis_stiffness_nm=(20.0, 6.0, 8.0))),
        rtol=1e-6,
        atol=1e-9,
    )
    np.testing.assert_array_equal(angles, snapshot)
    assert report.any_out_of_envelope is True
    assert all(v.out_of_envelope_indices == (0,) for v in report.envelope_violations)
    assert all(
        v.max_axis_excess_deg[0] == pytest.approx(5.0, rel=1e-9)
        and v.max_axis_excess_deg[1:] == (0.0, 0.0)
        for v in report.envelope_violations
    )
    assert report.results["flexion_nm"].values[0] > 10.0


def test_sweep_rejects_invalid_inputs_and_invents_no_defaults() -> None:
    import inspect

    z = np.zeros((1, 3))
    p = _params()
    with pytest.raises(ValueError):
        sweep_envelope_limits(
            z, z, envelopes=(ENVELOPE,), params=p, rtol=1e-6, atol=1e-9
        )
    with pytest.raises(ValueError):
        sweep_passive_params(
            z, z, envelope=ENVELOPE, params_list=(p,), rtol=1e-6, atol=1e-9
        )
    with pytest.raises(ValueError):
        run_sensitivity_sweep(
            z,
            z,
            envelopes=(ENVELOPE, ENVELOPE),
            params_list=(p,),
            rtol=1e-6,
            atol=1e-9,
        )
    with pytest.raises(ValueError):
        sweep_envelope_limits(
            z,
            z,
            envelopes=(ENVELOPE, ENVELOPE),
            params=p,
            rtol=1e-6,
            atol=1e-9,
            variant_labels=("only_one",),
        )
    for fn in (sweep_envelope_limits, sweep_passive_params, run_sensitivity_sweep):
        sig = inspect.signature(fn)
        for required in ("rtol", "atol"):
            assert sig.parameters[required].default is inspect.Parameter.empty
    for fn, name in (
        (sweep_envelope_limits, "params"),
        (sweep_envelope_limits, "envelopes"),
        (sweep_passive_params, "params_list"),
        (sweep_passive_params, "envelope"),
    ):
        assert inspect.signature(fn).parameters[name].default is inspect.Parameter.empty


@pytest.mark.parametrize("param", ("rtol", "atol"))
@pytest.mark.parametrize(
    "bad_value",
    (
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        math.nan,
        np.nan,
        math.inf,
        -math.inf,
        -1e-6,
        -1.0,
        "1e-6",
        None,
        1 + 0j,
        [0.0],
        10**400,
    ),
)
def test_sweep_api_rejects_invalid_tolerances(param: str, bad_value: object) -> None:
    tag_a = SourceTag("caller_supplied", "synthetic damping A")
    tag_b = SourceTag("caller_supplied", "synthetic damping B")
    p_a = PassiveWristParams((0.0, 0.0, 0.0), 0.0, (0.2, 0.0, 0.0), tag_a)
    p_b = PassiveWristParams((0.0, 0.0, 0.0), 0.0, (0.8, 0.0, 0.0), tag_b)
    widened = replace(
        ENVELOPE, hard_deg=((-90.0, 100.0), (-50.0, 40.0), (-100.0, 100.0))
    )
    angles = np.zeros((1, 3))
    rates = np.array([[2.0, 0.0, 0.0]])
    tols: dict[str, object] = {"rtol": 1e-6, "atol": 0.0}
    tols[param] = bad_value

    with pytest.raises(ValueError):
        sweep_passive_params(
            angles,
            rates,
            envelope=ENVELOPE,
            params_list=(p_a, p_b),
            **tols,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        sweep_envelope_limits(
            angles,
            rates,
            envelopes=(ENVELOPE, widened),
            params=p_a,
            **tols,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        run_sensitivity_sweep(
            angles,
            rates,
            envelopes=(ENVELOPE, ENVELOPE),
            params_list=(p_a, p_b),
            **tols,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        classify_sensitivity(
            {"flexion_nm": (0.4, 1.6)},
            **tols,  # type: ignore[arg-type]
        )


def test_sweep_classifies_per_frame_not_peak_only() -> None:
    tag = SourceTag("caller_supplied", "synthetic")
    p_low = PassiveWristParams((5.0, 6.0, 8.0), 4.0, (0.2, 0.0, 0.0), tag)
    p_mid = PassiveWristParams((10.0, 6.0, 8.0), 4.0, (0.2, 0.0, 0.0), tag)
    p_high = PassiveWristParams((15.0, 6.0, 8.0), 4.0, (0.2, 0.0, 0.0), tag)
    angles = np.deg2rad([[75.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rates = np.array([[0.0, 0.0, 0.0], [-30.0, 0.0, 0.0]])

    stiff = sweep_passive_params(
        angles,
        rates,
        envelope=ENVELOPE,
        params_list=(p_low, p_high),
        rtol=1e-6,
        atol=1e-9,
    )
    assert stiff.results["flexion_nm"].values == pytest.approx((6.0, 6.0))
    assert stiff.labels()["flexion_nm"] == "limit_determined"
    assert stiff.labels()["total_nm"] == "limit_determined"
    assert stiff.labels()["radial_deviation_nm"] == "limit_independent"
    assert stiff.labels()["pronation_nm"] == "limit_independent"

    wide = replace(ENVELOPE, hard_deg=((-90.0, 100.0), (-50.0, 40.0), (-100.0, 100.0)))
    lim = sweep_envelope_limits(
        angles,
        rates,
        envelopes=(ENVELOPE, wide),
        params=p_mid,
        rtol=1e-6,
        atol=1e-9,
    )
    assert lim.results["flexion_nm"].values == pytest.approx((6.0, 6.0))
    assert lim.labels()["flexion_nm"] == "limit_determined"
    assert lim.labels()["total_nm"] == "limit_determined"
    assert lim.labels()["pronation_nm"] == "limit_independent"
