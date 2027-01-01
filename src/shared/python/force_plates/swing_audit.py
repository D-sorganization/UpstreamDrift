"""Compare time-aligned bilateral plate and model wrenches (#15776)."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.shared.python.biomechanics.grf_cop_filtering import (
    GrfHysteresisConfig,
    compute_raw_fz_hysteresis,
    filter_wrench_per_stance,
)
from src.shared.python.biomechanics.grf_cop_physics import compute_cop_and_free_moment
from src.shared.python.force_plates import FOOT_LABELS

_Array = NDArray[np.float64]
_CUTOFF_HZ = 18.0


def _read(path: Path) -> tuple[_Array, float, _Array, _Array]:
    fields = ("time_s", "body_weight_n", "plate", "model")
    with np.load(path, allow_pickle=False) as bundle:
        if not set(fields).issubset(bundle.files):
            raise ValueError(f"Swing requires {fields}")
        arrays = [bundle[name] for name in fields]
        if any(a.dtype.kind not in "iuf" for a in arrays):
            raise ValueError("Expected real numeric arrays")
        t, bw, plate, model = (a.astype(np.float64) for a in arrays)
    if not all(np.isfinite(a).all() for a in (t, bw, plate, model)):
        raise ValueError("Non-finite swing data")
    if bw.ndim or bw <= 0 or t.ndim != 1 or t.size < 2:
        raise ValueError("Expected positive scalar body weight and a time vector")
    dt = np.diff(t)
    if dt[0] <= 0 or not np.allclose(dt, dt[0], rtol=1e-6, atol=0):
        raise ValueError("Expected increasing, uniformly sampled times")
    if 1 / dt[0] <= 2 * _CUTOFF_HZ:
        raise ValueError("Sample rate must resolve the filter cutoff")
    for w in (plate, model):
        if w.shape != (len(t), 2, 6) or np.any(w[:, :, 2] < 0):
            raise ValueError("Expected (frames, 2, 6) wrenches with nonnegative Fz")
        if np.any(w[w[:, :, 2] == 0] != 0):
            raise ValueError("An unloaded foot must have a zero wrench")
    return t, float(bw), plate, model


def _traces(t: _Array, w: _Array, cfg: GrfHysteresisConfig) -> pd.DataFrame:
    frames = []
    filtered = w.copy()
    labels = []
    for i, foot in enumerate((*FOOT_LABELS, "total")):
        total = foot == "total"
        raw = w.sum(axis=1) if total else w[:, i]
        gate = compute_raw_fz_hysteresis(t, raw[:, 2], cfg)
        stance = np.asarray(gate.in_contact) & (raw[:, 2] >= cfg.release_n)
        if total:
            smooth = filtered.sum(axis=1)
        else:
            smooth, info = filter_wrench_per_stance(
                t, raw, stance, effective_cutoff_hz=_CUTOFF_HZ
            )
            if "nyquist" in info.fallback_reason:
                raise ValueError("Sample rate too low for dual-pass design")
            if not np.isfinite(smooth).all():
                raise ValueError("Non-finite filtered wrench")
            filtered[:, i] = smooth
            labels.append(f"{foot}={info.label} {info.fallback_reason}".strip())
        data = pd.DataFrame({"foot": foot, "time_s": t})
        data["filter"] = ", ".join(labels) if total else labels[-1]
        for prefix, stream in (("raw_", raw), ("", smooth)):
            valid = stance & (stream[:, 2] >= cfg.release_n)
            xy = np.full((len(t), 2), np.nan)
            if valid.any():
                cop, _ = compute_cop_and_free_moment(stream[valid])
                xy[valid] = cop[:, :2]
            data[prefix + "fz_n"] = stream[:, 2]
            data[prefix + "x_m"], data[prefix + "y_m"] = xy.T
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def audit_swing(path: Path) -> pd.DataFrame:
    """Read one aligned NPZ swing and report raw and filtered model minus plate.

    Supply time_s, body_weight_n and plate/model (T, left/right, Fx Fy Fz Mx My Mz).
    Ground-on-golfer SI wrenches share a fixed world origin on the z=0 plate plane.
    CoP gaps are NaN. Totals sum wrenches before solving for CoP.
    """
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        t, weight, plate, model = _read(path)
        cfg = GrfHysteresisConfig(body_weight_n=weight)
        actual = _traces(t, plate, cfg)
        predicted = _traces(t, model, cfg)
        result = actual[["time_s", "foot"]].copy()
        for source, trace in (("plate", actual), ("model", predicted)):
            result[source + "_filter"] = trace["filter"]
        for prefix in ("raw_", ""):
            for field in ("fz_n", "x_m", "y_m"):
                key = prefix + field
                result[prefix + "plate_" + field] = actual[key]
                result[prefix + "model_" + field] = predicted[key]
                result[prefix + "residual_" + field] = predicted[key] - actual[key]
        return result
