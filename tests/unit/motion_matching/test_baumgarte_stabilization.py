"""Offline failing-first suite for UpstreamDrift#18078 (WP3b module slice)."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import baumgarte_stabilization as bg

pytestmark = pytest.mark.unit
apply = bg.apply_baumgarte_stabilization
ON = bg.BaumgarteConfig(enabled=True, omega=5.0)
Z = np.zeros(2)


def test_disabled_is_bit_identical_and_inputs_untouched() -> None:
    drift = np.array([0.125, -0.75, -0.0])
    phi, rate = np.array([0.01, -0.02, 0.005]), np.array([0.2, -0.1, 0.05])
    before = [a.tobytes() for a in (drift, phi, rate)]
    for cfg in (bg.BaumgarteConfig(), bg.BaumgarteConfig(enabled=True)):
        res = apply(drift, phi, rate, config=cfg, dt_s=0.002)
        assert res.drift_stabilized.tobytes() == before[0]
        assert res.drift_stabilized.flags.writeable is False
        assert (res.stability_status, res.cfl_product) == ("disabled", 0.0)
    assert [a.tobytes() for a in (drift, phi, rate)] == before


def test_perturbed_rollout_decays_only_when_enabled() -> None:
    dt, cfg = 0.002, bg.BaumgarteConfig(enabled=True, omega=25.0)
    e0 = np.array([0.02, -0.015, 0.01, 0.05, -0.03, 0.02])
    ed0 = np.array([0.15, -0.10, 0.08, -0.20, 0.12, -0.05])
    e, ed = e0.copy(), ed0.copy()
    for _ in range(150):
        res = apply(np.zeros(6), e, ed, config=cfg, dt_s=dt)
        ed = ed - dt * res.drift_stabilized
        e = e + dt * ed
    assert np.linalg.norm(e) < 0.05 * np.linalg.norm(e0)
    assert np.linalg.norm(ed) < 0.05 * np.linalg.norm(ed0)
    assert np.linalg.norm(e0 + 150 * dt * ed0) > np.linalg.norm(e0)
    meta = res.to_metadata()
    assert meta["enabled"] is True
    assert (meta["alpha"], meta["beta"]) == pytest.approx((50.0, 625.0))


@pytest.mark.parametrize(
    "raw",
    [
        {"omega": -1.0},
        {"alpha": -0.1, "beta": 1.0},
        {"alpha": 1.0, "beta": -5.0},
        {"kv": -0.5, "kp": 2.0},
        {"kv": 1.0, "kp": -2.0},
        {"omega": 10.0, "alpha": 5.0},
        {"alpha": 1.0, "kv": 1.0},
        {"omega": 1e200},
        {"omega": float("nan")},
        {"beta": float("inf")},
        {"alpha": 10**400},
    ],
)
def test_bad_gains_refused(raw: dict[str, Any]) -> None:
    with pytest.raises(bg.BaumgarteGainError) as exc:
        bg.BaumgarteConfig.from_dict({"enabled": True, **raw})
    assert exc.value.code == "BAUMGARTE_GAIN_ERROR"


@pytest.mark.parametrize(
    "overrides,error,code",
    [
        ({"phi": np.zeros(5)}, bg.BaumgarteShapeError, "SHAPE_ERROR"),
        ({"phi": np.zeros((1, 2))}, bg.BaumgarteShapeError, "SHAPE_ERROR"),
        (
            {"jacobian": np.zeros((5, 3)), "q_vel": np.zeros(3)},
            bg.BaumgarteShapeError,
            "SHAPE_ERROR",
        ),
        ({"phi": np.array([True, False])}, bg.BaumgarteTypeError, "TYPE_ERROR"),
        ({"drift": np.array([np.nan, 0.0])}, bg.BaumgarteTypeError, "NONFINITE"),
        ({"dt_s": True}, bg.BaumgarteTypeError, "TYPE_ERROR"),
        ({"dt_s": 0.0}, bg.BaumgarteTimeStepError, "DT_ERROR"),
        ({"dt_s": -1e-3}, bg.BaumgarteTimeStepError, "DT_ERROR"),
    ],
)
def test_bad_inputs_refused(
    overrides: dict[str, Any], error: type[bg.BaumgarteError], code: str
) -> None:
    kwargs = {"drift": Z, "phi": Z, "phi_dot": Z, "config": ON, **overrides}
    with pytest.raises(error) as exc:
        apply(**kwargs)
    assert exc.value.code == f"BAUMGARTE_{code}"


@pytest.mark.parametrize(
    "kwargs",
    [{"omega": True}, {"alpha": np.bool_(True)}, {"enabled": 1}],
)
def test_bool_smuggling_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(bg.BaumgarteTypeError):
        bg.BaumgarteConfig(**kwargs)


def test_cyclic_and_deep_config_refused_without_recursion() -> None:
    cyclic: dict[str, Any] = {"enabled": True}
    cyclic["self"] = cyclic
    deep: dict[str, Any] = {}
    for _ in range(bg.MAX_CONFIG_DEPTH + 4):
        deep = {"nested": deep}
    for raw in (cyclic, deep):
        with pytest.raises(bg.BaumgarteConfigDepthError):
            bg.BaumgarteConfig.from_dict(raw)


def test_cfl_diagnostic(caplog: pytest.LogCaptureFixture) -> None:
    cfg = bg.BaumgarteConfig(enabled=True, omega=100.0)
    ok = apply(Z, Z, Z, config=cfg, dt_s=0.002)
    assert (ok.stability_status, ok.cfl_product) == ("stable", pytest.approx(0.2))
    with caplog.at_level(logging.WARNING):
        bad = apply(Z, Z, Z, config=cfg, dt_s=0.01)
    assert bad.stability_status == "cfl_exceeded"
    assert "cfl" in caplog.text.lower()


def _record() -> tuple[bg.BaumgarteResult, tuple[np.ndarray, ...], dict[str, Any]]:
    arrays = (np.array([1.0, -2.0]), np.array([0.01, 0.02]), np.array([0.1, -0.1]))
    kwargs: dict[str, Any] = {
        "config": bg.BaumgarteConfig(enabled=True, alpha=30.0, beta=200.0),
        "dt_s": 0.002,
        "post_step": (np.array([3.0, 4.0]), Z),
    }
    return apply(*arrays, **kwargs), arrays, kwargs


def test_explicit_gains_and_verifier_accepts_genuine_record() -> None:
    res, (drift, phi, rate), kwargs = _record()
    expected = drift + 30.0 * rate + 200.0 * phi
    assert res.drift_stabilized == pytest.approx(expected, rel=1e-12)
    assert res.phi_norm_post == pytest.approx(5.0)
    bg.verify_baumgarte_result(res, drift, phi, rate, **kwargs)


@pytest.mark.parametrize(
    "forged",
    [
        {"stability_status": "cfl_exceeded"},
        {"cfl_product": 0.0},
        {"alpha": 31.0},
        {"phi_norm_pre": 0.0},
        {"enabled": False},
        {"drift_stabilized": np.array([1.0, -2.0])},
    ],
)
def test_verifier_rejects_forged_record(forged: dict[str, Any]) -> None:
    res, arrays, kwargs = _record()
    with pytest.raises(bg.BaumgarteRecordError):
        bg.verify_baumgarte_result(
            dataclasses.replace(res, **forged), *arrays, **kwargs
        )
