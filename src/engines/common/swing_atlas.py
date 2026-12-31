"""Deterministic world-frame torque atlas. See docs/physics/directional_authority.md."""

import hashlib
import json
import platform
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy
from pydantic import BaseModel, ConfigDict, Field, InstanceOf
from scipy.stats import rankdata

from src.engines.common.directional_authority import Authority
from src.engines.common.torque_protocol import load_protocol

_SHA = r"^[0-9a-f]{40}$"
Vector = tuple[float, float, float]
Excluded = Literal[
    "missing_impact",
    "contact_switch_excluded",
    "nonfinite_result",
    "no_available_margin",
]


class _Record(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )


class Provenance(_Record):
    """One declared pulse protocol per run, pinned before analysis."""

    data_kind: Literal["synthetic", "recorded"]
    run_id: str = Field(pattern=r"^[a-z0-9-]+$")
    ud_commit: str = Field(pattern=_SHA)
    protocol_revision: str = Field(pattern=_SHA)
    tolerance: float = Field(ge=0)
    penalty: float = Field(gt=0)


class Frame(_Record):
    """One phase. Supply world geometric Jacobian columns in torque-axis order."""

    swing: str = Field(pattern=r"\S")
    trunk: Literal["free", "coupled"]
    phase: float = Field(ge=0, le=1)
    contact: Literal["free", "hard_box_verified"]
    authority: InstanceOf[Authority]
    direction: Vector
    residual: Vector
    geometry: tuple[Vector, ...]
    torque: tuple[float, ...]
    sensitivity: tuple[float | Excluded, ...]
    frozen: tuple[float, ...]


def _rho(a: list[float], s: list[float]) -> float | None:
    if len(set(a)) < 2 or len(set(s)) < 2:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(s))[0, 1])


def _append(f: Frame, p: Provenance, tables: dict[str, list[Any]]) -> None:
    a = f.authority
    n = len(a.joints)
    if any(len(x) != n for x in (f.geometry, f.torque, f.sensitivity, f.frozen)):
        raise ValueError("expected one sample per torque axis")
    if (f.torque < a.bounds[:, 0]).any() or (f.torque > a.bounds[:, 1]).any():
        raise ValueError("realized torque outside certified box")
    unit = abs(np.linalg.norm(f.direction) - 1) <= 3 * np.finfo(float).eps
    if not unit or not np.array_equal(f.direction @ a.columns, a.leverage):
        raise ValueError("direction inconsistent with authority")
    key = f.model_dump(include={"swing", "trunk", "phase"})
    tables["supports"].append(
        dict(
            **key,
            contact=f.contact,
            direction=f.direction,
            G=a.columns.tolist(),
            bounds=a.bounds.tolist(),
            zonotope=a.support,
            ellipsoid=a.ellipsoid_support,
        )
    )
    fit = a.select(f.residual, tolerance=p.tolerance, penalty=p.penalty)
    tables["inverse"].append(
        dict(
            **key,
            residual=f.residual,
            bounded=fit.bounded,
            subset=fit.subset,
            torque=None if fit.torque is None else fit.torque.tolist(),
            effort_torque=fit.effort_torque.tolist(),
        )
    )
    arms = np.linalg.norm(f.geometry, axis=1)
    ranks = rankdata(-arms)
    valid_a, valid_s, valid_arms, gains = [], [], [], []
    for i, s in enumerate(f.sensitivity):
        axis = dict(**key, joint=a.joints[i], axis=i)
        potential = float(a.authority[i])
        tables["realized"].append(
            dict(
                **axis,
                A_j=potential,
                torque=f.torque[i],
                alignment=a.alignment[i],
                acceleration=(a.columns[:, i] * f.torque[i]).tolist(),
                projected=a.leverage[i] * f.torque[i],
            )
        )
        gain = None
        if isinstance(s, str):
            tables["exclusions"].append(dict(**axis, reason=s))
        else:
            valid_arms.append(float(arms[i]))
            valid_a.append(potential)
            valid_s.append(s)
            if f.frozen[i]:
                gain = abs(s / f.frozen[i]) - 1
        gains.append(gain)
        tables["observations"].append(
            dict(
                **axis,
                arm=arms[i],
                null_rank=ranks[i],
                A_j=potential,
                frozen=f.frozen[i],
                S_j=None if isinstance(s, str) else s,
                gain=gain,
            )
        )
    rho = _rho(valid_a, valid_s)
    null_rho = _rho(valid_arms, valid_s)
    tables["heatmaps"].append(
        dict(
            **key,
            joints=a.joints,
            A_j=a.authority.tolist(),
            gain=gains,
            S_j=[None if isinstance(s, str) else s for s in f.sensitivity],
            rho=rho,
            null_rho=null_rho,
            rho_difference=None if rho is None or null_rho is None else rho - null_rho,
            paired_axes=len(valid_s),
        )
    )


def _headline(rows: list[dict[str, Any]]) -> dict[str, int]:
    deltas = [r["rho_difference"] for r in rows if r["rho_difference"] is not None]
    return {
        "above_null": sum(x > 0 for x in deltas),
        "tied": sum(x == 0 for x in deltas),
        "below_null": sum(x < 0 for x in deltas),
        "undefined": len(rows) - len(deltas),
        "negative_rho": sum(r["rho"] is not None and r["rho"] < 0 for r in rows),
    }


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def export_atlas(
    directory: Path,
    frames: Iterable[Frame],
    provenance: Provenance,
    *,
    repository: Path | None = None,
) -> Path:
    """Write a new bundle and return its manifest. Never overwrite an existing run."""
    p = Provenance.model_validate(provenance)
    protocol = load_protocol()
    if p.data_kind == "recorded":
        protocol.require_ancestor(repository, p.protocol_revision, p.ud_commit)
    names = (
        "observations",
        "exclusions",
        "supports",
        "heatmaps",
        "realized",
        "inverse",
    )
    tables: dict[str, list[Any]] = {name: [] for name in names}
    indexed = {}
    for frame in frames:
        key = (frame.swing, frame.trunk, frame.phase)
        if key in indexed:
            raise ValueError("duplicate swing, trunk and phase")
        indexed[key] = frame
    if not indexed:
        raise ValueError("empty atlas")
    for key in sorted(indexed):
        _append(indexed[key], p, tables)
    counts = {name: len(tables[name]) for name in ("observations", "exclusions")}
    payload = dict(
        **tables,
        provenance=p.model_dump(),
        counts=counts,
        headline=_headline(tables["heatmaps"]),
        units={
            "arm": "m",
            "A_j": "m/s²",
            "S_j": "m/s/(N m)",
            "frozen": "m/s/(N m)",
            "G": "m/s²/(N m)",
            "torque": "N m",
            "bounds": "N m",
            "effort_torque": "N m",
            "zonotope": "m/s²",
            "ellipsoid": "m/s²",
            "residual": "m/s²",
            "bounded": "m/s²",
            "acceleration": "m/s²",
            "projected": "m/s²",
            "phase": "1",
            "tolerance": "m/s²",
            "penalty": "m²/s⁴",
            "gain": "1",
            "alignment": "1",
            "rho": "1",
            "null_rho": "1",
            "rho_difference": "1",
        },
        contours={
            "metric": protocol.metric,
            "levels": protocol.levels,
            "thresholds_path": protocol.path,
            "thresholds_sha256": protocol.sha256,
            "empirical_status": "unavailable",
        },
    )
    files = {f"{name}.json": _encode(value) for name, value in payload.items()}
    manifest = {
        "schema_version": "affinedrift.reproducibility-bundle/v1",
        "bundle_id": p.run_id,
        "protocol_id": protocol.protocol_id,
        "source": {
            "repository": "D-sorganization/UpstreamDrift",
            "commit": p.ud_commit,
        },
        "environment_pins": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "artifacts": [
            {
                "path": name,
                "byte_size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "kind": "result"
                if name in {"counts.json", "headline.json"}
                else "data",
            }
            for name, raw in sorted(files.items())
        ],
        "declared_results": [
            {
                "name": name,
                "value": count,
                "unit": "axes",
                "absolute_tolerance": 0,
                "evidence_path": "counts.json",
                "evidence_key": name,
            }
            for name, count in counts.items()
        ],
    }
    files["bundle_manifest.json"] = _encode(manifest)
    directory.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        (directory / name).write_bytes(raw)
    return directory / "bundle_manifest.json"
