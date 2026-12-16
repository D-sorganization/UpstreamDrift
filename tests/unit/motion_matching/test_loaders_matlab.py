"""Tests for the ``.mat`` club-target loader (issue #4477).

Integration-style tests load the documented synthetic ``.mat`` fixture in
``tests/fixtures/club_swing_synthetic/`` (#16772; see its ``PROVENANCE.md``).
Pure-unit tests (rotation rejection, missing path) run unconditionally with
synthetic data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
from src.shared.python.motion_matching import (
    AlignOptions,
    ClubTarget,
    load_club_target_mat,
)
from src.shared.python.motion_matching.loaders.matlab_dataset import (
    _stamped_impact_index,
)

from ._fixtures import repo_root

#: Analytic impact clubface speed of the synthetic fixture (generate_fixture.py).
_SYNTHETIC_IMPACT_SPEED_MPS = 45.0
_EXCEL_RELATIVE = (
    "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/"
    "golf_gui/Motion Capture Plotter/Wiffle_ProV1_club_3D_data.xlsx"
)
# Physical-plausibility band for a driver-class swing.
_DRIVER_SPEED_BAND_MPS = (35.0, 60.0)


def _excel_path() -> Path | None:
    try:
        from src.motion_capture.capture_registry import (
            CaptureRegistryError,
            resolve_capture,
        )

        return resolve_capture("club-workbook-wiffle")
    except CaptureRegistryError:
        p = repo_root() / _EXCEL_RELATIVE
        return p if p.is_file() else None


def _clubhead_speed_at(target: ClubTarget) -> float:
    """Central-difference clubhead speed at ``target.impact_idx`` (1-based)."""
    i = int(target.impact_idx) - 1
    n = target.clubhead.shape[0]
    if i <= 0 or i >= n - 1:
        raise AssertionError(
            f"impact_idx={target.impact_idx} too close to edge of array of len {n}"
        )
    dt = float(target.time[i + 1] - target.time[i - 1])
    v = (target.clubhead[i + 1] - target.clubhead[i - 1]) / dt
    return float(np.linalg.norm(v))


def _make_synthetic_mat(
    path: Path,
    *,
    bad_rotation: bool = False,
    n: int = 50,
) -> None:
    """Write a minimal synthetic .mat file matching the documented schema.

    When ``bad_rotation`` is True, replace the first rotation with a reflection
    (``det = -1``) so the loader's rotation-validity check rejects it.
    """
    fs = 240.0
    time = (np.arange(n) - n // 2) / fs
    # Linearly moving clubhead and butt; both safely below 5 m position cap.
    butt = np.column_stack(
        [
            0.1 * time,
            np.zeros(n),
            np.zeros(n),
        ]
    )
    clubhead = butt + np.array([0.0, 0.0, 1.0])
    rot = np.tile(np.eye(3, dtype=np.float64), (n, 1, 1))
    if bad_rotation:
        # Reflection: flip one column => det = -1.
        rot[0] = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    dircos_flat = rot.reshape(n, 9)
    data = {
        "time": time,
        "midhands_xyz": butt,
        "midhands_dircos": dircos_flat,
        "clubface_xyz": clubhead,
        "clubface_dircos": dircos_flat,
    }
    params = {
        "impact_frame": int(n // 2 + 1),
        "Impact": int(n // 2 + 1),
        "Address": 1,
        "TopOfBackswing": 1,
        "Finish": int(n),
        "swing_start": 1,
        "backswing_start": 1,
    }
    savemat(str(path), {"data": data, "params": params})


# ---------------------------------------------------------------------------
# Integration test against the documented synthetic fixture (#16772)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_synthetic_fixture_loads_onto_sim_grid(tmp_path: Path) -> None:
    """The synthetic pair loads with a stamped impact and a driver-class speed."""
    from tests.fixtures.club_swing_synthetic.generate_fixture import write_fixture

    target = load_club_target_mat(write_fixture(tmp_path)[0], AlignOptions())

    assert target.time.shape == (301,)
    assert int(target.impact_idx) == 251
    speed = _clubhead_speed_at(target)
    lo, hi = _DRIVER_SPEED_BAND_MPS
    assert lo <= speed <= hi
    assert speed == pytest.approx(_SYNTHETIC_IMPACT_SPEED_MPS, abs=0.5)


# ---------------------------------------------------------------------------
# Pure unit tests with synthetic data
# ---------------------------------------------------------------------------


def test_reflect_rotation_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad_rotation.mat"
    _make_synthetic_mat(bad, bad_rotation=True)
    with pytest.raises(ValueError, match="rotation"):
        load_club_target_mat(bad, AlignOptions())


def test_synthetic_mat_loads_to_clubtarget(tmp_path: Path) -> None:
    good = tmp_path / "good.mat"
    _make_synthetic_mat(good)
    target = load_club_target_mat(good, AlignOptions())
    assert isinstance(target, ClubTarget)


def test_missing_path_raises() -> None:
    from src.shared.python.core.contracts import PreconditionError

    with pytest.raises((FileNotFoundError, ValueError, PreconditionError)):
        load_club_target_mat("does/not/exist.mat", AlignOptions())


def test_stamped_impact_uses_zero_crossing() -> None:
    """When the time vector spans t=0, the stamped impact is the t=0 row."""
    time = np.linspace(-0.5, 0.5, 121)

    class _P:
        Impact = 1  # would be wrong as a row index; should be ignored

    idx = _stamped_impact_index(time, _P())
    assert idx == int(np.argmin(np.abs(time)))
    assert abs(float(time[idx])) < 1e-9


def test_stamped_impact_falls_back_to_params(tmp_path: Path) -> None:
    """When time does not span t=0, fall back to params.Impact (1-based)."""
    time = np.linspace(0.05, 0.5, 50)

    class _P:
        Impact = 10

    idx = _stamped_impact_index(time, _P())
    assert idx == 9  # 10 (1-based) - 1


def test_stamped_impact_rejects_out_of_range_params() -> None:
    time = np.linspace(0.05, 0.5, 50)

    class _P:
        Impact = 9999

    with pytest.raises(ValueError, match="out of range"):
        _stamped_impact_index(time, _P())
