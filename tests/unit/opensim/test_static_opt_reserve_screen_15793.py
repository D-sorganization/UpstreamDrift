"""Failing-first tests for #15793 Slice A6-1: Track B Static Optimization reserve screen."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.opensim_parity.static_opt_reserve_screen import (
    SETTINGS_PATH,
    ActivationBoundsError,
    MomentBalanceError,
    ReserveDemandExceededError,
    ReserveScreenContractError,
    ReserveScreenSettings,
    ReserveScreenSettingsError,
    StaticOptReservePayloadV1,
    load_screen_settings,
    require_screen_pass,
    screen_static_opt_reserves,
)

pytestmark = pytest.mark.unit

N_FRAMES, N_COORDS = 11, 3
COORDS = ("hip_flexion_r", "lumbar_extension", "elbow_flex_r")


def _settings() -> ReserveScreenSettings:
    return load_screen_settings()


def _payload(**overrides: Any) -> StaticOptReservePayloadV1:
    s = _settings()
    t = np.linspace(0.0, 1.0, N_FRAMES)
    id_moments = np.column_stack([40.0 * np.sin(2.0 * t + k) for k in range(N_COORDS)])
    reserves = np.full((N_FRAMES, N_COORDS), 0.5)
    base: dict[str, Any] = {
        "track_id": s.track_id,
        "model_sha256": "a" * 64,
        "motion_sha256": "b" * 64,
        "converged": True,
        "coordinate_names": COORDS,
        "muscle_names": tuple(f"m{i:02d}" for i in range(s.n_muscles)),
        "time_s": t,
        "activations": np.full((N_FRAMES, s.n_muscles), 0.3),
        "id_moments_nm": id_moments,
        "muscle_moments_nm": id_moments - reserves,
        "reserve_torques_nm": reserves,
    }
    base.update(overrides)
    return StaticOptReservePayloadV1(**base)


def test_settings_come_from_the_versioned_config_file() -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    s = _settings()
    assert raw["package"] == "A6-1" and raw["epic"] == 15793
    assert s.reserve_ratio_max == raw["reserve_ratio_max"]["value"]
    assert s.reserve_peak_nm_max == raw["reserve_peak_nm_max"]["value"]
    assert s.peak_id_floor_nm == raw["peak_id_floor_nm"]["value"]
    assert s.n_muscles == raw["n_muscles"]["value"]
    for key in ("reserve_ratio_max", "reserve_peak_nm_max", "peak_id_floor_nm"):
        assert raw[key]["basis"].strip()


def test_passing_payload_reports_hand_computed_metrics() -> None:
    p = _payload()
    r = screen_static_opt_reserves(p)
    peak_id = float(np.max(np.abs(p.id_moments_nm)))
    assert r.passed is True
    assert r.flagged_coordinates == ()
    assert r.reserve_peak_nm == pytest.approx(0.5)
    assert r.reserve_ratio == pytest.approx(0.5 / peak_id)
    for k, name in enumerate(COORDS):
        col_peak = float(np.max(np.abs(p.id_moments_nm[:, k])))
        assert r.coordinates[name]["reserve_ratio"] == pytest.approx(0.5 / col_peak)
        assert r.coordinates[name]["reserve_peak_nm"] == pytest.approx(0.5)
    require_screen_pass(r)


def test_one_coordinate_with_high_reserve_demand_is_flagged() -> None:
    s = _settings()
    p = _payload()
    reserves = p.reserve_torques_nm.copy()
    reserves[:, 2] = (
        0.8 * s.reserve_peak_nm_max
    )  # under the peak limit, over the ratio limit
    p = _payload(
        reserve_torques_nm=reserves, muscle_moments_nm=p.id_moments_nm - reserves
    )
    r = screen_static_opt_reserves(p)
    assert r.passed is False
    assert r.flagged_coordinates == ("elbow_flex_r",)
    with pytest.raises(ReserveDemandExceededError, match="elbow_flex_r"):
        require_screen_pass(r)


def test_reserve_peak_above_limit_fails_the_screen() -> None:
    s = _settings()
    p = _payload()
    reserves = p.reserve_torques_nm.copy()
    reserves[5, 0] = s.reserve_peak_nm_max * 1.5
    p = _payload(
        reserve_torques_nm=reserves, muscle_moments_nm=p.id_moments_nm - reserves
    )
    r = screen_static_opt_reserves(p)
    assert r.passed is False
    assert "hip_flexion_r" in r.flagged_coordinates
    assert r.reserve_peak_nm == pytest.approx(s.reserve_peak_nm_max * 1.5)


def test_small_moments_use_the_peak_id_floor() -> None:
    s = _settings()
    tiny = np.full((N_FRAMES, N_COORDS), s.peak_id_floor_nm / 100.0)
    reserves = np.full(
        (N_FRAMES, N_COORDS), s.reserve_ratio_max * s.peak_id_floor_nm / 2.0
    )
    r = screen_static_opt_reserves(
        _payload(
            id_moments_nm=tiny,
            reserve_torques_nm=reserves,
            muscle_moments_nm=tiny - reserves,
        )
    )
    assert r.passed is True
    assert r.reserve_ratio == pytest.approx(s.reserve_ratio_max / 2.0)


def test_reserves_that_do_not_close_the_moment_balance_are_refused() -> None:
    """Zero-reported reserves cannot hide demand: muscle + reserve must equal ID."""
    p = _payload()
    with pytest.raises(MomentBalanceError, match="balance"):
        screen_static_opt_reserves(
            _payload(reserve_torques_nm=np.zeros_like(p.reserve_torques_nm))
        )


@pytest.mark.parametrize("bad", [1.0 + 1e-6, -1e-6])
def test_activations_outside_unit_interval_are_refused(bad: float) -> None:
    acts = _payload().activations.copy()
    acts[3, 7] = bad
    with pytest.raises(ActivationBoundsError, match="activation"):
        screen_static_opt_reserves(_payload(activations=acts))


def test_unconverged_solution_is_refused() -> None:
    with pytest.raises(ReserveScreenContractError, match="converge"):
        screen_static_opt_reserves(_payload(converged=False))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("track_id", "track_a_canonical_v2", "track_id"),
        ("model_sha256", "A" * 64, "model_sha256"),
        ("motion_sha256", "b" * 63, "motion_sha256"),
        ("converged", 1, "converged"),
        ("coordinate_names", ("a", "a", "b"), "coordinate_names"),
        ("coordinate_names", ("a", "", "b"), "coordinate_names"),
        ("muscle_names", ("m0",), "muscle"),
        ("time_s", np.array([0.0, 0.5, 0.5, 1.0, 1, 1, 1, 1, 1, 1, 1.0]), "time_s"),
        ("time_s", np.array([0.0]), "time_s"),
        ("time_s", [0.0, 1.0], "time_s"),
        ("activations", np.full((N_FRAMES, 3), 0.3), "activations"),
        ("id_moments_nm", np.ones((N_FRAMES, 2)), "id_moments_nm"),
        ("id_moments_nm", np.ones((N_FRAMES, N_COORDS), dtype=bool), "id_moments_nm"),
        ("id_moments_nm", np.ones((N_FRAMES, N_COORDS), dtype=object), "id_moments_nm"),
        (
            "reserve_torques_nm",
            np.full((N_FRAMES, N_COORDS), math.nan),
            "reserve_torques_nm",
        ),
        (
            "muscle_moments_nm",
            np.full((N_FRAMES, N_COORDS), math.inf),
            "muscle_moments_nm",
        ),
    ],
)
def test_input_contracts_raise(field: str, value: Any, match: str) -> None:
    with pytest.raises(ReserveScreenContractError, match=match):
        screen_static_opt_reserves(_payload(**{field: value}))


def test_payload_type_and_settings_type_are_checked() -> None:
    with pytest.raises(TypeError, match="StaticOptReservePayloadV1"):
        screen_static_opt_reserves(cast(Any, dataclasses.asdict(_payload())))
    with pytest.raises(TypeError, match="ReserveScreenSettings"):
        screen_static_opt_reserves(_payload(), settings=cast(Any, {"x": 1}))


def test_receipt_hash_is_deterministic_and_tracks_content() -> None:
    a = screen_static_opt_reserves(_payload())
    b = screen_static_opt_reserves(_payload())
    assert a.receipt_sha256 == b.receipt_sha256
    assert len(a.receipt_sha256) == 64
    c = screen_static_opt_reserves(_payload(motion_sha256="c" * 64))
    assert c.receipt_sha256 != a.receipt_sha256
    assert a.settings_sha256 == _settings().sha256


def test_caller_arrays_are_not_mutated() -> None:
    p = _payload()
    before = {
        k: v.copy()
        for k, v in dataclasses.asdict(p).items()
        if isinstance(v, np.ndarray)
    }
    screen_static_opt_reserves(p)
    for key, arr in before.items():
        assert np.array_equal(getattr(p, key), arr)


def _write(tmp_path: Path, mutate: Any) -> Path:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["reserve_ratio_max"].update(value=True),
        lambda r: r["reserve_ratio_max"].update(value=-0.1),
        lambda r: r["reserve_peak_nm_max"].update(value=0.0),
        lambda r: r["peak_id_floor_nm"].update(value="5"),
        lambda r: r["activation_bound_tol"].update(value=-1.0),
        lambda r: r["moment_balance_rel_tol"].update(value=float("inf")),
        lambda r: r["n_muscles"].update(value=80.0),
        lambda r: r["reserve_ratio_max"].update(basis=" "),
        lambda r: r.pop("reserve_peak_nm_max"),
        lambda r: r.update(schema="other/v1"),
        lambda r: r.update(track_id=""),
    ],
)
def test_malformed_settings_are_refused(tmp_path: Path, mutate: Any) -> None:
    with pytest.raises(ReserveScreenSettingsError):
        load_screen_settings(_write(tmp_path, mutate))


def test_settings_loader_rejects_missing_and_non_json_files(tmp_path: Path) -> None:
    with pytest.raises(ReserveScreenSettingsError, match="cannot read"):
        load_screen_settings(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ReserveScreenSettingsError, match="JSON"):
        load_screen_settings(bad)
