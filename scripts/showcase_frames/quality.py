"""Fail-closed screening for fitted swing renders. See docs/development/showcase_quality.md."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
RADIUS_M = 0.021335


def _club(name: object) -> str:
    aliases = {"driver": "driver", "iron7": "iron7", "7-iron": "iron7", "iron": "iron7"}
    if not isinstance(name, str) or name.strip().casefold() not in aliases:
        raise ValueError("Unknown club")
    return aliases[name.strip().casefold()]


@dataclass(frozen=True)
class SwingEvidence:
    """World positions are metres, Z up. Shoulder rows are protraction, elevation."""

    dt_s: float
    shoulders_deg: Array
    grip_m: Array
    bend_deg: Array
    deflection_m: Array
    ball_m: Array
    face_m: Array
    normal: Array
    address_face_m: Array
    tee_m: float


def _array(values: Array, shape: tuple[int, ...]) -> Array:
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite values with shape {shape}")
    return a


def check_swing(e: SwingEvidence) -> dict[str, float]:
    """Reject incomplete, implausible or misregistered evidence before rendering."""
    if not np.isfinite(e.dt_s) or e.dt_s <= 0:
        raise ValueError("Invalid time step")
    n = len(e.grip_m)
    if n < 3:
        raise ValueError("Insufficient grip samples")
    grip = _array(e.grip_m, (n, 3))
    bend = _array(e.bend_deg, (n,))
    delta = _array(e.deflection_m, (n,))
    protraction, elevation = _array(e.shoulders_deg, (2, 2)).T
    ball, face, normal, address = (
        _array(v, (3,)) for v in (e.ball_m, e.face_m, e.normal, e.address_face_m)
    )
    acceleration = np.linalg.norm(np.diff(grip, n=2, axis=0) / e.dt_s**2, axis=1)
    failures = []
    if np.any((protraction <= 0) | (protraction > 45)):
        failures.append("address protraction")
    if np.max(abs(elevation)) > 15:
        failures.append("address elevation")
    if np.max(abs(bend)) > 20:
        failures.append("shaft bend")
    if delta.min() < 0 or delta.max() > 0.18:
        failures.append("shaft deflection")
    if acceleration.max() > 800 or acceleration.max() > max(
        250, 4 * np.percentile(acceleration, 99)
    ):
        failures.append("grip acceleration")
    if not 0 <= e.tee_m <= 0.09 or abs(ball[2] - RADIUS_M - e.tee_m) > 0.001:
        failures.append("tee height")
    if (
        not np.isclose(np.linalg.norm(normal), 1)
        or np.linalg.norm(ball - face - normal * RADIUS_M) > 0.01
    ):
        failures.append("face contact")
    if address[2] < 0 or np.linalg.norm(ball - address) > 0.25:
        failures.append("address placement")
    if failures:
        raise ValueError("Render rejected: " + ", ".join(failures))
    return {
        "peak_bend_deg": float(np.max(abs(bend))),
        "peak_deflection_m": float(delta.max()),
        "peak_acceleration_m_s2": float(acceleration.max()),
    }


def record_source(registry: Path, clip: str, club: str, bundle: Path) -> str:
    """Pin each club to one immutable input within a serial package build."""
    club = _club(club)
    if not clip.strip() or not club.strip() or not bundle.stat().st_size:
        raise ValueError("Missing clip, club or source")
    digest = _digest(bundle)
    sources = (
        json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    )
    if any(name != _club(name) for name in sources):
        raise ValueError("Noncanonical club in motion source registry; rebuild package")
    entry = sources.setdefault(club, {"sha256": digest, "clips": {}})
    if entry["sha256"] != digest:
        raise ValueError(f"Motion source mismatch for {club} in {clip}")
    entry["clips"][clip] = bundle.name
    temp = registry.with_suffix(".tmp")
    temp.write_text(json.dumps(sources, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(registry)
    return digest


def fitted_track(
    spec: dict[str, object], track: Array, club: str, model_order: list[str]
) -> Array:
    """Map a matched chain to scalar model coordinates without solving a second shaft."""
    description = spec.get("club")
    if not isinstance(description, dict) or _club(description.get("name")) != _club(
        club
    ):
        raise ValueError("Unexpected club")
    shaft = description.get("shaft")
    if not isinstance(shaft, dict) or shaft.get("model") != "chain":
        raise ValueError("Missing fitted shaft")
    order = spec.get("coordinate_order")
    if (
        not isinstance(order, list)
        or len(order) != len(model_order)
        or len(set(order)) != len(order)
        or set(order) != set(model_order)
    ):
        raise ValueError("Non-bijective coordinate map")
    values = _array(track, (len(track), len(order)))
    bends = shaft.get("coordinates")
    if not isinstance(bends, list) or not bends or not set(bends) <= set(order):
        raise ValueError("Missing shaft coordinates")
    if not np.any(values[:, [order.index(name) for name in bends]]):
        raise ValueError("Unfitted shaft")
    return values[:, [order.index(name) for name in model_order]]


def _check_source(path: Path, club: str, evidence: SwingEvidence) -> None:
    """Validate the decoded bundle before recording any render-source identity."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    try:
        source = InputBundle.load(path)
    except (OSError, KeyError, TypeError) as error:
        raise ValueError("Invalid fitted motion bundle") from error
    labels = (
        source.reference_engine,
        source.provenance.get("source_kind", ""),
        source.provenance.get("replay_mode", ""),
    )
    if (
        not source.reference_engine.strip()
        or not source.provenance
        or any("demo" in str(label).casefold() for label in labels)
    ):
        raise ValueError("Missing fitted provenance or demo source")
    fitted_track(
        json.loads(source.spec_bytes),
        source.reference_q,
        club,
        list(source.coordinate_order),
    )
    if len(source.reference_q) != len(evidence.grip_m) or source.dt_s != evidence.dt_s:
        raise ValueError("Motion bundle clock differs from evidence")


def _check_ball(
    club: str, frames: list[dict[str, object]], evidence: SwingEvidence
) -> None:
    if not frames or len(frames) > len(evidence.grip_m):
        raise ValueError("Incomplete motion evidence")
    shown = np.asarray(frames[0].get("ball"), dtype=float)
    if shown.shape != (3,) or not np.allclose(
        shown, evidence.ball_m, atol=1e-6, rtol=0
    ):
        raise ValueError("Timeline ball differs from checked address")
    tee = evidence.tee_m
    if club == "driver" and not 0.035 - 1e-6 <= tee <= 0.055 + 1e-6:
        raise ValueError("Driver tee outside address band")
    if club == "iron7" and abs(tee) > 1e-6:
        raise ValueError("Iron ball must rest on turf")


def admit_timeline(work: Path, key: str) -> None:
    """Screen ball timelines and explicitly declared matches before Blender starts."""
    timeline = work / f"tl_{key}.json"
    data = json.loads(timeline.read_text(encoding="utf-8"))
    if "motion" not in data and not any("ball" in frame for frame in data["frames"]):
        return
    motion = data.get("motion")
    if not isinstance(motion, dict) or not all(
        isinstance(motion.get(k), str) and motion[k]
        for k in ("bundle", "club", "sha256")
    ):
        raise ValueError("Missing motion evidence for swing")
    club = _club(motion["club"])
    bundle = work / motion["bundle"]
    path = work / f"quality_{key}.npz"
    with np.load(path, allow_pickle=False) as z:
        for name, file in (
            ("mesh", work / f"mesh_{key}.npz"),
            ("timeline", timeline),
            ("static", work / f"static_{key}.json"),
        ):
            if str(z[name]) != _digest(file):
                raise ValueError(f"Stale {name} evidence")
        if str(z["source"]) != motion["sha256"] or _digest(bundle) != motion["sha256"]:
            raise ValueError("Stale motion source")
        e = SwingEvidence(
            float(z["dt_s"]),
            z["shoulders_deg"],
            z["grip_m"],
            z["bend_deg"],
            z["deflection_m"],
            z["ball_m"],
            z["face_m"],
            z["normal"],
            z["address_face_m"],
            float(z["tee_m"]),
        )
        check_swing(e)
        _check_ball(club, data["frames"], e)
        _check_source(bundle, club, e)
    record_source(work / "motion_sources.json", key, club, bundle)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal_timeline(
    work: Path, key: str, club: str, bundle: Path, evidence: SwingEvidence
) -> None:
    """Bind a checked motion and exact exported assets to a serial render job."""
    club = _club(club)
    check_swing(evidence)
    timeline = work / f"tl_{key}.json"
    data = json.loads(timeline.read_text(encoding="utf-8"))
    _check_ball(club, data["frames"], evidence)
    _check_source(bundle, club, evidence)
    if any(any((work / f"{prefix}_{key}").glob("*/*.png")) for prefix in ("fr", "ks")):
        if "motion" not in data:
            raise ValueError("Existing frames have no motion evidence")
        admit_timeline(work, key)
        if _club(data["motion"]["club"]) != club or data["motion"]["sha256"] != _digest(
            bundle
        ):
            raise ValueError("Existing frames belong to another source")
    digest = record_source(work / "motion_sources.json", key, club, bundle)
    data["motion"] = {"club": club, "bundle": str(bundle.resolve()), "sha256": digest}
    timeline.write_text(json.dumps(data), encoding="utf-8")
    np.savez(
        work / f"quality_{key}.npz",
        **asdict(evidence),
        source=digest,
        mesh=_digest(work / f"mesh_{key}.npz"),
        timeline=_digest(timeline),
        static=_digest(work / f"static_{key}.json"),
    )
