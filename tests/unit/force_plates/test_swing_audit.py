"""Recorded bilateral wrench audit contracts for #15776."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.shared.python.force_plates.swing_audit import audit_swing

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _swing(n: int = 500) -> dict[str, np.ndarray]:
    plate = np.zeros((n, 2, 6))
    plate[:, :, 2:] = [[100, 10, 20, 0], [300, -15, -90, 0]]
    model = plate.copy()
    model[:, 0, 2:5] = [200, 10, 30]
    return {
        "time_s": np.arange(n) / 250,
        "body_weight_n": np.array(400.0),
        "plate": plate,
        "model": model,
    }


def test_wrench_sum_and_signed_residuals(tmp_path: Path) -> None:
    path = tmp_path / "swing.npz"
    np.savez(path, allow_pickle=False, **_swing())
    data = audit_swing(path)
    assert len(data) == 1500
    first = data[data.time_s == 0].set_index("foot")
    assert first.loc["left", "raw_plate_x_m"] == pytest.approx(-0.2, rel=1e-12)
    assert first.loc["right", "model_fz_n"] == pytest.approx(300, rel=1e-12)
    assert first.loc["left", "residual_y_m"] == pytest.approx(-0.05, rel=1e-12)
    net = first.loc["total"]
    for key, expected in {
        "plate_fz_n": 400,
        "model_fz_n": 500,
        "residual_fz_n": 100,
        "plate_x_m": 0.175,
        "model_x_m": 0.12,
        "residual_x_m": -0.055,
        "residual_y_m": 0.0025,
    }.items():
        assert net[key] == pytest.approx(expected, rel=1e-12)


def test_zero_phase_preserves_known_offset(tmp_path: Path) -> None:
    swing = _swing()
    t = swing["time_s"]
    pulse = np.exp(-(((t - 0.8) / 0.05) ** 2))
    shift = 17
    for source, lag in (("plate", 0), ("model", shift)):
        w = swing[source][:, 0]
        w[:, 4] = -w[:, 2] * (np.roll(pulse, lag) + 0.1 * np.sin(160 * np.pi * t))
    path = tmp_path / "pulse.npz"
    np.savez(path, allow_pickle=False, **swing)
    data = audit_swing(path)
    left = data[data.foot == "left"]
    for source, lag in (("plate", 0), ("model", shift)):
        smooth = left[f"{source}_x_m"].to_numpy()
        assert np.argmax(np.correlate(smooth, pulse, "full")) - len(t) + 1 == lag
        assert np.argmax(smooth) == np.argmax(pulse) + lag
        raw = left[f"raw_{source}_x_m"].to_numpy()
        target = np.roll(pulse, lag)
        assert np.linalg.norm(smooth - target) < 0.2 * np.linalg.norm(raw - target)


def test_break_and_short_stance(tmp_path: Path) -> None:
    swing = _swing(20)
    swing["plate"][5:, 0] = 0
    path = tmp_path / "gap.npz"
    np.savez(path, allow_pickle=False, **swing)
    data = audit_swing(path)
    left = data[data.foot == "left"]
    assert left.plate_x_m.iloc[5:].isna().all()
    assert left.residual_x_m.iloc[5:].isna().all()
    assert left.model_x_m.notna().all()
    assert "short_span" in left.plate_filter.iloc[0]
    assert left.plate_x_m.iloc[4] == left.raw_plate_x_m.iloc[4]
    assert data[data.foot == "total"].plate_x_m.iloc[-1] == pytest.approx(
        0.3, rel=1e-12
    )


@pytest.mark.parametrize("field", ["plate", "model", "time_s", "body_weight_n"])
@pytest.mark.parametrize("case", ["nan", "inf", "shape", "range", "empty", "missing"])
def test_reject_forged_bundle(tmp_path: Path, field: str, case: str) -> None:
    swing = _swing()
    values = swing[field]
    if case == "missing":
        del swing[field]
    elif case == "empty":
        swing[field] = np.array([])
    elif case == "shape":
        swing[field] = values[None]
    elif case == "range":
        if values.ndim == 3:
            values[-1, 1, 2] = -1
        else:
            values.flat[-1] = -1
    else:
        values.flat[-1] = float(case)
    path = tmp_path / "forged.npz"
    np.savez(path, allow_pickle=False, **swing)
    with pytest.raises(ValueError):
        audit_swing(path)


def test_report_is_repeatable(tmp_path: Path) -> None:
    path = tmp_path / "trial.npz"
    np.savez(path, allow_pickle=False, **_swing())
    command = [
        sys.executable,
        "-m",
        "scripts.audit_grf_cop",
        str(path),
        "--output",
        str(tmp_path),
    ]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[3])
    files = [tmp_path / name for name in ("audit.csv", "README.md")]
    before = [f.read_bytes() for f in files]
    assert b"residual_x_m" in before[0] and b"trial.npz" in before[1]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[3])
    assert before == [f.read_bytes() for f in files]


@pytest.mark.parametrize(
    "case", ["irregular", "slow", "bool", "complex", "short", "unloaded"]
)
def test_invalid_clock_or_wrench(tmp_path: Path, case: str) -> None:
    swing = _swing()
    if case == "irregular":
        swing["time_s"][-1] += 0.001
    elif case == "slow":
        swing["time_s"] *= 10
    elif case == "short":
        swing = _swing(1)
    elif case == "unloaded":
        swing["plate"][0, 0, 2] = 0
    else:
        swing["model"] = swing["model"].astype(case)
    path = tmp_path / "invalid.npz"
    np.savez(path, allow_pickle=False, **swing)
    with pytest.raises(ValueError):
        audit_swing(path)
