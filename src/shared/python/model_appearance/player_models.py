"""Source-attributed player candidates on the current full-body golfer pipeline.

Dimensions are published priors; segment proportions and visual likeness are
interpretations, not measured player anatomy or fitted historical motion.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeGuard

from src.shared.python.model_appearance.schema import (
    AppearanceDocument,
    document_from_dict,
    document_to_dict,
    physics_spec_sha256,
    save_appearance,
)

CATALOG = Path(__file__).resolve().parents[3] / "config/player_appearance_presets.json"


def player_ids() -> tuple[str, ...]:
    """Return the stable sorted identifiers in the public appearance catalog."""
    return tuple(sorted(json.loads(CATALOG.read_text(encoding="utf-8"))["players"]))


def player_profile(player: str) -> dict[str, Any]:
    """Return a fresh profile; reject unknown IDs instead of guessing a subject."""
    profiles = json.loads(CATALOG.read_text(encoding="utf-8"))["players"]
    if player not in profiles:
        raise ValueError(f"Unknown player {player!r}; choose {sorted(profiles)}")
    return profiles[player]


def player_appearance(player: str) -> AppearanceDocument:
    """Appearance usable directly on any compatible existing full-body spec."""
    return document_from_dict(player_profile(player)["appearance"])


def _finite_number(value: Any) -> TypeGuard[int | float]:
    """Reject booleans, nonnumeric inputs and numbers too large to convert."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def mass_prior(
    profile: Mapping[str, Any], override_kg: float | None = None
) -> dict[str, Any]:
    """Resolve a profile's mass, or a bounded sensitivity override when unknown.

    Postcondition: an unmeasured mass is never labelled measured or published.
    An ``unknown`` profile still carries a provisional catalog mass, which is
    reported as ``provisional_estimate``; an override is accepted only for such
    a profile and must lie inside its documented prior bounds.  A published
    mass rejects overrides.
    """
    status = profile.get("mass_status", "published")
    if status not in ("published", "unknown"):
        raise ValueError("mass_status must be published or unknown")
    if status == "unknown":
        bounds = profile.get("mass_prior_bounds_kg")
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or not all(_finite_number(value) and value > 0 for value in bounds)
            or not bounds[0] < bounds[1]
        ):
            raise ValueError("unknown mass needs finite positive prior bounds")
        low, high = float(bounds[0]), float(bounds[1])
        note = profile.get("mass_uncertainty_note")
        uncertainty_note = str(note).strip() if note else "mass is unmeasured"
        provisional = profile.get("mass_kg")
        if not _finite_number(provisional) or not low <= provisional <= high:
            raise ValueError(
                f"unknown mass needs a provisional mass_kg within [{low}, {high}] kg"
            )
        if override_kg is None:
            return {
                "status": "provisional_estimate",
                "mass_kg": float(provisional),
                "bounds_kg": [low, high],
                "uncertainty_note": uncertainty_note,
            }
        if not _finite_number(override_kg) or not low <= override_kg <= high:
            raise ValueError(
                f"mass override must be finite and within [{low}, {high}] kg"
            )
        return {
            "status": "bounded_override",
            "mass_kg": float(override_kg),
            "bounds_kg": [low, high],
            "uncertainty_note": uncertainty_note,
        }
    if override_kg is not None:
        raise ValueError("a mass override applies only to an unknown mass")
    mass = profile.get("mass_kg")
    if not _finite_number(mass) or mass <= 0:
        raise ValueError("published mass must be finite and positive")
    return {"status": "published", "mass_kg": float(mass)}


def frame_prior(profile: str | Mapping[str, Any]) -> dict[str, Any]:
    """Resolve an explicit frame assumption and its non-physical provenance.

    ``profile`` may be a catalog slug or an already-loaded profile mapping.
    An unmeasured mass keeps its ``unknown`` status and reports the provisional
    catalog estimate with its documented prior bounds, rather than being
    silently invented (#15920, Moe Norman).
    """
    if isinstance(profile, str):
        profile = player_profile(profile)
    setting = profile.get("frame_prior")
    if setting is None:
        prior: dict[str, Any] = {"method": "unknown", "value": 0.0}
        if profile.get("mass_status") == "unknown":
            resolved = mass_prior(profile)
            prior.update(
                mass_status=profile["mass_status"],
                mass_kg=resolved["mass_kg"],
                mass_prior_bounds_kg=resolved["bounds_kg"],
                uncertainty_note=resolved["uncertainty_note"],
            )
        return prior
    if not isinstance(setting, dict):
        raise ValueError("frame_prior must be an object or null")
    method = setting.get("method")
    if method == "override":
        value, reason = setting.get("value"), setting.get("rationale")
        if (
            not _finite_number(value)
            or abs(value) > 1
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("frame override needs a bounded value and rationale")
        return {"method": method, "value": float(value), "rationale": reason}
    if method != "height_mass":
        raise ValueError("unknown frame prior method")
    if profile.get("mass_status") == "unknown":
        raise ValueError(
            "height_mass prior needs a sourced mass; the catalog mass is unmeasured"
        )
    height, mass = profile.get("stature_m"), profile.get("mass_kg")
    if any(not _finite_number(v) or v <= 0 for v in (height, mass)):
        raise ValueError("frame proxy needs finite positive stature and mass")
    index, sources = setting.get("source_index"), profile.get("sources")
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not isinstance(sources, list)
        or not 0 <= index < len(sources)
        or not isinstance(sources[index], dict)
        or not isinstance(sources[index].get("url"), str)
        or not sources[index]["url"].strip()
    ):
        raise ValueError("frame proxy needs an explicit source index")
    height = float(profile["stature_m"])
    mass = float(profile["mass_kg"])
    try:
        raw = math.sqrt((mass / 78.0) * (1.71 / height) ** 3)
    except OverflowError as exc:
        raise ValueError("frame proxy inputs are out of range") from exc
    if not math.isfinite(raw):
        raise ValueError("frame proxy inputs are out of range")
    value = max(-1.0, min(1.0, (raw - 1.0) / 0.18))
    return {
        "method": method,
        "value": value,
        "raw_transverse_scale": raw,
        "saturated": raw < 0.82 or raw > 1.18,
        "source": sources[index],
        "reference_stature_m": 1.71,
        "reference_mass_kg": 78.0,
        "formula": "sqrt((M/78)*(1.71/H)^3); b=clip((s-1)/0.18,-1,1)",
        "assumption": "equal density and similar relative segment lengths; not measured girths",
    }


def build_player_spec(
    player: str,
    club: str = "driver",
    *,
    club_spec: Any | None = None,
    mass_override_kg: float | None = None,
) -> dict[str, Any]:
    """Build a newly sized current-model candidate, including the flexible shaft.

    This intentionally changes physics. Existing C3D motion/torques require a
    new fit; callers wanting only a skin must use :func:`player_appearance`.
    ``club_spec`` restates ``club`` with the player's own published club (#16097)
    and is recorded in the calibration receipt.  ``mass_override_kg`` supplies a
    bounded sensitivity mass for a golfer whose true mass is unmeasured
    (#15920); without one, the catalog's provisional estimate is used.  Either
    way the resolution is recorded in the calibration receipt and is never
    labelled a measurement.
    """
    from src.shared.python.model_appearance.player_stature import (
        build_stature_calibrated,
    )

    profile = player_profile(player)
    mass = mass_prior(profile, mass_override_kg)
    spec, calibration = build_stature_calibrated(
        profile["stature_m"],
        mass["mass_kg"],
        club,
        frame_build=frame_prior(profile)["value"],
        # Passed only when set, so wrappers and test doubles written against the
        # established signature keep working (#16097).
        **({"club_spec": club_spec} if club_spec is not None else {}),
    )
    if profile.get("mass_status") == "unknown":
        calibration = {**calibration, "mass_resolution": mass}
    spec["subject"]["neutral_visual_calibration"] = calibration
    return spec


def build_tiger_2000_spec() -> dict[str, Any]:
    """Tiger Woods's sized candidate built on his sourced 2000 driver (#16097).

    The catalogue 45.5 in graphite driver is replaced by the Titleist Titanium
    975D on a 43.5 in Dynamic Gold X100 steel shaft; compile it with
    ``club_hand_partition=True`` for a club subtree that carries the club only.
    Sizing is unchanged, so a historical motion fitted to the old club needs a
    new fit.
    """
    from src.shared.python.motion_matching.club_models import TIGER_2000_975D_X100

    return build_player_spec("tiger_woods", "driver", club_spec=TIGER_2000_975D_X100)


def export_player(
    player: str,
    output: Path,
    club: str = "driver",
    *,
    base_spec: Path | None = None,
    cap_style: str | None = None,
    club_spec: Any | None = None,
    club_hand_partition: bool = False,
) -> Path:
    """Write MJCF, spec, sidecar and receipt; a supplied base keeps all physics.

    Without ``base_spec`` this builds a separately sized anatomy candidate.
    Never applies published dimensions implicitly to an existing fitted spec.
    ``cap_style`` overrides only the visual head setting and is schema-validated
    before the output directory or any export files are created. ``club_spec``
    restates ``club`` (ignored with a ``base_spec``, which carries its own);
    ``club_hand_partition`` compiles the club without the welded hand mass.
    """
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    profile, doc = player_profile(player), player_appearance(player)
    if cap_style is not None:
        head_changes: dict[str, Any] = {"cap_style": cap_style}
        if cap_style in {"flat_cap", "newsboy_cap"}:
            head_changes["cap_brim"] = 0.12
        if cap_style == "straw_hat":
            head_changes["cap_material"] = "hat_straw"
        elif (
            cap_style
            in {
                "baseball_cap",
                "baseball_cap_structured",
                "flat_cap",
                "newsboy_cap",
            }
            and doc.head.cap_material == "hat_straw"
        ):
            head_changes["cap_material"] = "cap_white"
        overridden = replace(doc, head=replace(doc.head, **head_changes))
        doc = document_from_dict(document_to_dict(overridden))
    spec = (
        build_player_spec(
            player,
            club,
            **({"club_spec": club_spec} if club_spec is not None else {}),
        )
        if base_spec is None
        else json.loads(Path(base_spec).read_text(encoding="utf-8"))
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(spec, indent=2).encode()
    (output / "model.json").write_bytes(raw + b"\n")
    save_appearance(doc, output / "model.appearance.json")
    (output / "model.visual.json").write_text(
        json.dumps({**spec, "appearance": document_to_dict(doc)}, indent=2) + "\n"
    )
    # Passed only when requested, so the default call keeps its established
    # shape for consumers that wrap or monkeypatch the exporter (#16097).
    compile_options: dict[str, Any] = (
        {"club_hand_partition": True} if club_hand_partition else {}
    )
    xml, metadata = export_full_body_mjcf(raw, appearance=doc, **compile_options)
    target = output / "model.xml"
    target.write_text(xml, encoding="utf-8")
    receipt = {
        "player": player,
        "mode": "sized_candidate" if base_spec is None else "appearance_only",
        "profile": profile,
        "calibration": spec.get("subject", {}).get("neutral_visual_calibration"),
        "physics_spec_sha256": physics_spec_sha256(spec),
        "coordinate_order": spec["coordinate_order"],
        "visual_definition": "model.visual.json",
        "export": metadata,
        "status": "visual interpretation; supplied base dimensions retained"
        if base_spec
        else "published-dimension candidate; motion unqualified",
    }
    if base_spec is None:
        receipt["frame_prior"] = frame_prior(profile)
    if cap_style is not None:
        receipt["appearance_override"] = {
            "head.cap_style": doc.head.cap_style,
            "head.cap_material": doc.head.cap_material,
            "head.cap_brim": doc.head.cap_brim,
        }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return target
