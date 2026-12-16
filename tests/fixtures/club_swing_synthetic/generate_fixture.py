"""Generate the synthetic club-swing ``.mat`` fixture pair (#16772).

The pair replaces the unattributed club-swing payloads removed under #16532. It
follows the raw + ``_targetKinematics`` schema documented in
``src/shared/python/motion_matching/loaders/matlab_dataset.py`` and read by the
Pinocchio ``club_target_adapter``. It is not measured data.

Kinematics: the club rotates in the global x-z plane about a fixed pivot, with
swing angle ``theta(t) = A * tanh(t / tau)``. The grip (mid-hands) and
clubface sit at fixed radii on the club axis, so the clubface speed peaks at
impact (``t = 0``) at ``R_CLUBFACE * A / tau`` = 45.0 m/s. Seeded Gaussian
marker noise (0.1 mm) is added to positions only.

The ``.mat`` pair is not committed: ``scripts/check_dataset_denylist.py``
(#16461) rejects tracked ``.mat`` payloads, so tests call :func:`write_fixture`
into a temporary directory. ``PROVENANCE.md`` pins the SHA-256 of each file.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

SEED = 16772
SAMPLE_RATE_HZ = 240.0
T_START_S = -0.30
T_END_S = 0.10
SWING_AMPLITUDE_RAD = 2.5
SWING_TAU_S = 0.1
R_GRIP_M = 0.70
R_CLUBFACE_M = 1.80
PIVOT_M = (0.0, 0.0, 1.5)
NOISE_SIGMA_M = 1.0e-4
STEM = "SYN_driver"
#: Analytic clubface speed at impact, m/s.
IMPACT_SPEED_MPS = R_CLUBFACE_M * SWING_AMPLITUDE_RAD / SWING_TAU_S

# MAT v5 files carry a 116-byte text header that scipy stamps with the
# creation time; pin it so regeneration is byte-identical.
_HEADER = b"MATLAB 5.0 MAT-file, synthetic club-swing fixture (UpstreamDrift #16772)"


def _rot_y(theta: np.ndarray) -> np.ndarray:
    """Return ``(N, 3, 3)`` rotations about +y."""
    c, s = np.cos(theta), np.sin(theta)
    rot = np.zeros((theta.size, 3, 3))
    rot[:, 0, 0], rot[:, 0, 2] = c, s
    rot[:, 1, 1] = 1.0
    rot[:, 2, 0], rot[:, 2, 2] = -s, c
    return rot


def build_arrays() -> dict[str, np.ndarray]:
    """Return the deterministic time, positions and rotations of the swing."""
    rng = np.random.default_rng(SEED)
    n = int(round((T_END_S - T_START_S) * SAMPLE_RATE_HZ)) + 1
    time = T_START_S + np.arange(n) / SAMPLE_RATE_HZ
    theta = SWING_AMPLITUDE_RAD * np.tanh(time / SWING_TAU_S)
    rot = _rot_y(theta)
    down = np.einsum("nij,j->ni", rot, np.array([0.0, 0.0, -1.0]))
    pivot = np.asarray(PIVOT_M)
    grip = pivot + R_GRIP_M * down + rng.normal(0.0, NOISE_SIGMA_M, (n, 3))
    face = pivot + R_CLUBFACE_M * down + rng.normal(0.0, NOISE_SIGMA_M, (n, 3))
    return {"time": time, "grip": grip, "face": face, "rot": rot}


def _mat_bytes(payload: dict[str, object]) -> bytes:
    buf = io.BytesIO()
    savemat(buf, payload, oned_as="column")
    raw = bytearray(buf.getvalue())
    raw[:116] = _HEADER.ljust(116, b" ")
    return bytes(raw)


def write_fixture(out_dir: Path) -> list[Path]:
    """Write the raw and resampled ``.mat`` pair into ``out_dir``.

    Postcondition: returns the two written paths, raw file first.
    """
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        raise ValueError(f"output directory does not exist: {out_dir}")
    arr = build_arrays()
    n = arr["time"].size
    impact_1based = int(np.argmin(np.abs(arr["time"]))) + 1
    dircos = arr["rot"].reshape(n, 9)
    raw = {
        "data": {
            "time": arr["time"],
            "midhands_xyz": arr["grip"],
            "midhands_dircos": dircos,
            "clubface_xyz": arr["face"],
            "clubface_dircos": dircos,
        },
        "params": {
            **dict.fromkeys(
                ("Address", "TopOfBackswing", "swing_start", "backswing_start"), 1
            ),
            "Impact": impact_1based,
            "impact_frame": impact_1based,
            "Finish": n,
        },
    }
    resampled = {
        "Time": arr["time"],
        "MH": arr["grip"],
        "MH_R": np.moveaxis(arr["rot"], 0, -1),
    }
    paths = [out_dir / f"{STEM}.mat", out_dir / f"{STEM}_targetKinematics.mat"]
    for path, payload in zip(paths, (raw, resampled), strict=True):
        path.write_bytes(_mat_bytes(payload))
    return paths


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: generate_fixture.py OUT_DIR")
    write_fixture(Path(sys.argv[1]))
