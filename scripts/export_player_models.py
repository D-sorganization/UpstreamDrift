"""Export and render source-attributed player appearance candidates.

Example: ``MUJOCO_GL=egl PYTHONPATH=.:src python scripts/export_player_models.py --output DIR``.
Review poses are hash-bound kinematic inputs, never captured swing motion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

PLAYERS = ("tiger_woods", "ben_hogan")
SIZE_DESKTOP = (1280, 960)
SIZE_PHONE = (390, 844)
_REPO_ROOT = Path(__file__).resolve().parents[1]
TIGER_2000_GATES = _REPO_ROOT / "src/config/tiger_2000_scorecard_gates.json"
TIGER_2000_DRIVER = _REPO_ROOT / "src/config/tiger_2000_driver_spec.json"
TIGER_2000_PLAYER = "tiger_woods"
MAX_OVERLAY_DT_S = 1.0 / 60.0
_CLUB_ROOT_SUFFIX = "Clubface Vector"
OVERLAY_RECORD = "overlay_alignment.json"
_CAPTURE_KEYS = (
    "manifest_json",
    "marker_validity",
    "model_markers_m",
    "target_markers_m",
    "time_s",
)


class Tiger2000Error(ValueError):
    """The exact Tiger Woods 2000 model cannot be honoured; nothing falls back."""


def load_driver_spec() -> dict[str, Any]:
    """Sourced Titleist 975D / Dynamic Gold X100 driver acceptance spec."""
    return json.loads(TIGER_2000_DRIVER.read_text(encoding="utf-8"))


def tiger_2000_sources(pin: dict[str, Any] | None = None) -> dict[str, bytes]:
    """Return the hash-verified pinned ``model.xml`` and ``model.visual.json``.

    Raises :class:`Tiger2000Error` on any archive or entry sha256 mismatch.
    """
    import zipfile

    if pin is None:
        gates = json.loads(TIGER_2000_GATES.read_text(encoding="utf-8"))
        pin = gates["pinned_reference"]
    archive = _REPO_ROOT / pin["model_archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != pin["model_archive_sha256"]:
        raise Tiger2000Error(f"archive sha256 mismatch for {archive}")
    out: dict[str, bytes] = {}
    with zipfile.ZipFile(archive) as zf:
        for key, entry, digest in (
            ("model.xml", "model_xml_entry", "model_xml_sha256"),
            ("model.visual.json", "model_visual_entry", "model_visual_sha256"),
        ):
            data = zf.read(pin[entry])
            if hashlib.sha256(data).hexdigest() != pin[digest]:
                raise Tiger2000Error(f"{pin[entry]} sha256 does not match the pin")
            out[key] = data
    return out


def _club_body_ids(model: Any) -> list[int]:
    roots = [
        b for b in range(model.nbody) if model.body(b).name.endswith(_CLUB_ROOT_SUFFIX)
    ]
    if len(roots) != 1:
        raise Tiger2000Error(f"expected one club root body, found {len(roots)}")
    ids = list(roots)
    for body in range(model.nbody):
        if model.body_parentid[body] in ids and body not in ids:
            ids.append(body)
    return ids


def measure_club(xml: bytes) -> dict[str, Any]:
    """Club mass, COM and inertia from the compiled MuJoCo model at ``qpos0``.

    Never reads club metadata.  COM and the inertia tensor about the COM are
    expressed in the club root body frame; the shaft linear density uses the
    non-tip shaft links (the tip link also carries the head).
    """
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string(xml.decode("utf-8"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = _club_body_ids(model)
    mass = float(sum(model.body_mass[b] for b in ids))
    com = sum(model.body_mass[b] * data.xipos[b] for b in ids) / mass
    inertia = np.zeros((3, 3))
    for b in ids:
        rot = data.ximat[b].reshape(3, 3)
        r = data.xipos[b] - com
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T
        inertia += model.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    root_rot = data.xmat[ids[0]].reshape(3, 3)
    links = sorted(b for b in ids if "Shaft Link" in model.body(b).name)
    spans = [
        np.linalg.norm(data.xpos[n] - data.xpos[b])
        for b, n in zip(links, links[1:], strict=False)
    ]
    return {
        "mass_kg": mass,
        "com_club_frame_m": (root_rot.T @ (com - data.xpos[ids[0]])).tolist(),
        "inertia_about_com_kg_m2": (root_rot.T @ inertia @ root_rot).tolist(),
        "shaft_linear_density_kg_m": float(
            sum(model.body_mass[b] for b in links[:-1]) / sum(spans)
        ),
    }


def verify_driver(
    club: dict[str, Any], metadata: dict[str, Any], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    """Failed checks of a measured club against the 975D spec (empty = authentic)."""
    import numpy as np

    shaft = spec["shaft"]
    steel = shaft["raw_mass_kg"] / shaft["raw_length_m"]
    inertia = np.asarray(club["inertia_about_com_kg_m2"], dtype=float)
    eig = np.linalg.eigvalsh((inertia + inertia.T) / 2.0)
    checks = (
        (
            "length_m",
            metadata["length_m"],
            spec["length_m"],
            spec["length_tolerance_m"],
        ),
        (
            "metadata_mass_kg",
            club["mass_kg"],
            metadata["total_mass_kg"],
            spec["metadata_mass_tolerance_kg"],
        ),
        (
            "shaft_steel_density",
            club["shaft_linear_density_kg_m"],
            steel,
            steel * shaft["linear_density_tolerance"],
        ),
    )
    failures = [
        {"check": name, "measured": got, "expected": want, "tolerance": tol}
        for name, got, want, tol in checks
        if not abs(got - want) <= tol
    ]
    physical = eig.min() > 0.0 and eig.max() <= eig.sum() - eig.max() + 1e-12
    if not physical or not np.allclose(inertia, inertia.T, atol=1e-12):
        failures.append({"check": "inertia_physical", "eigenvalues": eig.tolist()})
    return failures


def export_tiger_2000(
    folder: Path,
    *,
    base_spec: Path | None = None,
    cap_style: str | None = None,
    overlay_capture: Path | None = None,
) -> Path:
    """Write the exact pinned Tiger 2000 model, its club certificate and overlay.

    A base spec or cap override would build a tour-average sized candidate, so
    both are refused.  ``club_verification.json`` records ``authentic`` and
    ``overlay_alignment.json`` the synced mocap/reference transform.
    """
    if base_spec is not None or cap_style is not None:
        raise Tiger2000Error(
            "Tiger Woods 2000 forbids the tour-average/sized-candidate fallback "
            "(--base-spec/--cap-style); only the pinned exact model is exported"
        )
    from src.shared.python.model_appearance.schema import (
        document_from_dict,
        save_appearance,
    )

    sources = tiger_2000_sources()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.xml").write_bytes(sources["model.xml"])
    (folder / "model.visual.json").write_bytes(sources["model.visual.json"])
    visual = json.loads(sources["model.visual.json"])
    spec = {k: v for k, v in visual.items() if k != "appearance"}
    (folder / "model.json").write_text(json.dumps(spec, indent=2) + "\n", "utf-8")
    save_appearance(
        document_from_dict(visual["appearance"]), folder / "model.appearance.json"
    )
    driver = load_driver_spec()
    club = measure_club(sources["model.xml"])
    failures = verify_driver(club, spec["club"], driver)
    report = {
        "authentic": not failures,
        "failures": failures,
        "measured_mujoco": club,
        "metadata": {k: spec["club"][k] for k in ("length_m", "total_mass_kg")},
        "driver": driver,
    }
    (folder / "club_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    export_overlay_alignment(folder, spec, overlay_capture)
    return folder / "model.xml"


def align_overlay(
    reference_t: Any,
    reference_points: Any,
    model_t: Any,
    model_points: Any,
    dt_s: float = MAX_OVERLAY_DT_S,
) -> dict[str, Any]:
    """Rigidly align model markers to reference markers on a shared time grid.

    Both ``(T, K, 3)`` series are linearly resampled onto one grid with step
    ``dt_s <= 1/60 s`` over their overlap; one Kabsch transform maps model to
    reference.  Returns the grid, the 4x4 transform and per-sample/overall RMSE.

    Each time axis must be finite and strictly increasing.  ``np.interp`` never
    validates ``xp``, so a rewound or duplicated axis is resampled into a
    plausible transform and a misleadingly low RMSE rather than failing.
    """
    import numpy as np

    from src.shared.python.body_part_viz.series_validation import (
        validate_strictly_increasing_times,
    )
    from src.shared.python.model_appearance.hand_backends.registration import (
        kabsch_rigid_transform,
    )

    if not 0.0 < dt_s <= MAX_OVERLAY_DT_S + 1e-12:
        raise ValueError(f"dt_s must be in (0, 1/60] s, got {dt_s!r}")
    series = []
    for label, (t, pts) in (
        ("reference", (reference_t, reference_points)),
        ("model", (model_t, model_points)),
    ):
        t, pts = np.asarray(t, float), np.asarray(pts, float)
        if pts.ndim != 3 or pts.shape[2] != 3 or pts.shape[0] != t.size:
            raise ValueError("points must be (T, K, 3) matching their times")
        try:
            validate_strictly_increasing_times(t.tolist())
        except ValueError as exc:
            raise Tiger2000Error(f"{label} time axis: {exc}") from exc
        series.append((t, pts))
    if series[0][1].shape[1] != series[1][1].shape[1]:
        raise ValueError("reference and model must have the same markers")
    start = max(series[0][0][0], series[1][0][0])
    stop = min(series[0][0][-1], series[1][0][-1])
    if stop <= start:
        raise ValueError("reference and model time ranges do not overlap")
    grid = np.linspace(start, stop, int(np.ceil((stop - start) / dt_s)) + 1)
    ref, mod = (
        np.stack(
            [
                [np.interp(grid, t, pts[:, k, a]) for a in range(3)]
                for k in range(pts.shape[1])
            ]
        ).transpose(2, 0, 1)
        for t, pts in series
    )
    transform = kabsch_rigid_transform(mod.reshape(-1, 3), ref.reshape(-1, 3))
    moved = mod @ transform[:3, :3].T + transform[:3, 3]
    err = np.sum((moved - ref) ** 2, axis=2)
    return {
        "times_s": grid.tolist(),
        "model_to_reference": transform.tolist(),
        "per_sample_rmse_m": np.sqrt(err.mean(axis=1)).tolist(),
        "alignment_rmse_m": float(np.sqrt(err.mean())),
    }


def _capture_series(
    capture: Path, resolved: list[str], identities: set[str]
) -> dict[str, Any]:
    """Overlay transform + RMSE of a ``matched-swing-candidate-v1`` capture npz.

    The capture's ``model_sha256`` must be one of ``identities`` (the exported
    model files): shared marker names alone do not prove its model markers came
    from this model. Only markers the exported spec resolves *and* that are
    valid on every sample enter the fit; interpolating a marker across its own
    gap would fake the RMSE.
    """
    import numpy as np

    with np.load(capture) as blob:
        missing = [key for key in _CAPTURE_KEYS if key not in blob.files]
        if missing:
            raise Tiger2000Error(f"capture holds no {missing}")
        manifest = json.loads(str(blob["manifest_json"]))
        claimed = manifest.get("model_sha256")
        if claimed not in identities:
            raise Tiger2000Error(
                f"capture model_sha256 {claimed!r} is not the exported model "
                "(model.xml / model.json); its markers cannot align this model"
            )
        names = manifest["marker_names"]
        times = np.asarray(blob["time_s"], dtype=float)
        valid = np.asarray(blob["marker_validity"], dtype=bool)
        if valid.shape != (times.size, len(names)):
            raise Tiger2000Error("marker_validity needs one cell per sample/marker")
        usable = [
            i for i, name in enumerate(names) if name in resolved and valid[:, i].all()
        ]
        if len(usable) < 3:
            raise Tiger2000Error(
                f"capture needs >=3 spec markers valid on every sample, got {len(usable)}"
            )
        index = np.asarray(usable, dtype=int)
        pair = tuple(
            np.asarray(blob[key], dtype=float)[:, index]
            for key in ("target_markers_m", "model_markers_m")
        )
    return {
        **align_overlay(times, pair[0], times, pair[1]),
        "markers": [names[i] for i in usable],
        "capture_model_sha256": claimed,
    }


def export_overlay_alignment(
    folder: Path, spec: dict[str, Any], capture: Path | None
) -> dict[str, Any]:
    """Write ``overlay_alignment.json``: synced overlay transform + alignment RMSE.

    Without a capture the pinned reference is image-observation only on an
    unverified timebase, so the record says that instead of inventing an RMSE.
    Raises ``Tiger2000Error`` before writing for an unusable capture.
    """
    if capture is None:
        record: dict[str, Any] = {
            "status": "not_established",
            "reason": "no --overlay-capture; the pinned video timebase is unverified",
        }
    else:
        resolved = sorted(
            name
            for name, mark in spec["marker_attachments"].items()
            if mark.get("offset_m")
        )
        identities = {
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (folder / "model.xml", folder / "model.json")
            if path.is_file()
        }
        record = {
            "status": "synced",
            "capture_sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
            "model_xml_sha256": hashlib.sha256(
                (folder / "model.xml").read_bytes()
            ).hexdigest(),
            **_capture_series(capture, resolved, identities),
        }
    (folder / OVERLAY_RECORD).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return record


def _bounds(model: Any, data: Any, mujoco: Any, indices: Any) -> tuple[Any, Any]:
    """Return exact geometry bounds for meshes and conservative sphere bounds."""
    import numpy as np

    points = []
    for i in indices:
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[i])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            points.append(
                model.mesh_vert[start : start + count]
                @ data.geom_xmat[i].reshape(3, 3).T
                + data.geom_xpos[i]
            )
        else:
            center, radius = data.geom_xpos[i], float(model.geom_rbound[i])
            points.append(np.stack((center - radius, center + radius)))
    if not points:
        raise ValueError("Cannot compute bounds for an empty geometry selection")
    stacked = np.concatenate(points)
    return stacked.min(axis=0), stacked.max(axis=0)


def _ground_shoes(model: Any, data: Any, mujoco: Any) -> float:
    """Shift the lowest sole vertex to z=0 for display, without contact claims."""
    soles = []
    for i in range(model.ngeom):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").lower()
        body = (model.body(int(model.geom_bodyid[i])).name or "").lower()
        if "sole" not in name or not any(part in body for part in ("calcn", "toes")):
            continue
        mesh = int(model.geom_dataid[i])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        soles.append(
            float(
                (
                    model.mesh_vert[start : start + count]
                    @ data.geom_xmat[i].reshape(3, 3).T
                    + data.geom_xpos[i]
                )[:, 2].min()
            )
        )
    if not soles:
        raise ValueError("Could not find named shoe-sole meshes to ground preview")
    shift = -min(soles)
    for name in ("TranslationInputZ", "PelvisTz"):
        try:
            address = int(model.joint(name).qposadr[0])
        except KeyError:
            continue
        data.qpos[address] += shift
        mujoco.mj_forward(model, data)
        return shift
    raise ValueError("No named root vertical translation joint found")


def _validated_review_pose(
    pose: dict[str, Any], spec: dict[str, Any], xml_bytes: bytes
) -> dict[str, float]:
    """Verify review-pose hashes and return finite q values keyed by coordinate."""
    import numpy as np

    from src.shared.python.model_appearance.schema import physics_spec_sha256

    spec_hash = physics_spec_sha256(spec)
    xml_hash = hashlib.sha256(xml_bytes).hexdigest()
    if pose.get("target_physics_spec_sha256") != spec_hash:
        raise ValueError("review pose does not match the model physics spec hash")
    if pose.get("target_model_xml_sha256") != xml_hash:
        raise ValueError("review pose does not match the model XML hash")
    names, q = pose.get("coordinate_order"), pose.get("q")
    spec_names = spec.get("coordinate_order")
    if not isinstance(names, list) or not isinstance(spec_names, list):
        raise ValueError("review pose and model need coordinate_order lists")
    if len(names) != len(set(names)) or set(names) != set(spec_names):
        raise ValueError("review-pose coordinates must exactly match model coordinates")
    values = np.asarray(q, dtype=float)
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError("review-pose q must contain one finite value per coordinate")
    return {name: float(value) for name, value in zip(names, values, strict=True)}


def _load_scene(
    xml_path: Path, spec: dict[str, Any], coordinates: dict[str, float] | None
) -> tuple[Any, Any, Any, Any, Any, float, float, float]:
    """Load an MJCF scene, optionally apply a verified pose, and measure fit bounds."""
    import mujoco
    import numpy as np

    from src.shared.python.model_appearance.head import (
        head_frame_in_body,
        resolve_head_anchor,
    )
    from src.shared.python.model_appearance.schema import load_appearance
    from src.shared.python.model_appearance.skinned_body import spec_body_poses

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    if coordinates is not None:
        for name, value in coordinates.items():
            try:
                address = int(model.joint(name).qposadr[0])
            except KeyError as exc:
                raise ValueError(
                    f"review-pose coordinate {name!r} is absent from MJCF"
                ) from exc
            data.qpos[address] = value
    mujoco.mj_forward(model, data)
    grounding = _ground_shoes(model, data, mujoco)
    all_geoms = np.flatnonzero(model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
    bodies = {
        int(i): (model.body(int(model.geom_bodyid[i])).name or "").lower()
        for i in all_geoms
    }
    names = {
        int(i): (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) or ""
        ).lower()
        for i in all_geoms
    }
    props = [
        i
        for i in all_geoms
        if any(p in bodies[int(i)] for p in ("/club", "/shaft", "clubface"))
        and not names[int(i)].endswith(("_hand", "_grip"))
    ]
    helpers = [
        i
        for i in all_geoms
        if names[int(i)].startswith(("visual_com_", "visual_frame_"))
    ]
    person = [
        int(i)
        for i in all_geoms
        if int(i) not in helpers
        and (int(i) not in props or names[int(i)].endswith(("_hand", "_grip")))
    ]
    head = [i for i in person if names[i].startswith("visual_head_")]
    if not person or not head:
        raise ValueError(f"MJCF has no named golfer or visual head geoms: {xml_path}")
    anchor = resolve_head_anchor(spec)
    if anchor is None:
        raise ValueError("player spec has no head anchor for front-view camera")
    head_pose = spec_body_poses(spec, coordinates)[anchor.body] @ head_frame_in_body(
        anchor, load_appearance(xml_path.with_name("model.appearance.json")).head
    )
    forward = head_pose[:3, 0]
    if np.linalg.norm(forward[:2]) < 1e-6:
        raise ValueError("head forward axis has no horizontal projection")
    front_azimuth = math.degrees(math.atan2(-forward[1], -forward[0])) % 360
    fit_low, fit_high = _bounds(model, data, mujoco, np.asarray([*person, *props]))
    body_low, body_high = _bounds(model, data, mujoco, np.asarray(person))
    return (
        model,
        data,
        (person, props, helpers, head),
        (fit_low, fit_high),
        grounding,
        float((body_high - body_low)[2]),
        float((fit_high - fit_low)[2]),
        front_azimuth,
    )


def _common_camera_distance(items: list[dict[str, Any]]) -> float:
    """Fit every selected player and pose to one shared full-body camera scale."""
    extent = 0.0
    for item in items:
        variants = (
            [None] if item["pose_values"] is None else [None, item["pose_values"]]
        )
        for coordinates in variants:
            scene = _load_scene(item["xml"], item["spec"], coordinates)
            extent = max(extent, scene[-2])
    return max(3.6, extent * 1.65)


def _render(
    xml: Path,
    out: Path,
    spec: dict[str, Any],
    coordinates: dict[str, float] | None,
    camera_distance: float,
) -> dict[str, Any]:
    """Render front, profile, head, and phone views at the shared camera scale."""
    import imageio.v3 as iio
    import mujoco
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    model, data, groups, fit, grounding, height, _extent, front_azimuth = _load_scene(
        xml, spec, coordinates
    )
    person, props, helpers, head = groups
    low, high = fit
    model.geom_rgba[np.asarray([*props, *helpers], dtype=int), 3] = 0
    head_low, head_high = _bounds(model, data, mujoco, np.asarray(head, dtype=int))
    center = (low + high) / 2
    views = {
        "front": (front_azimuth, center, camera_distance),
        "profile": ((front_azimuth + 90.0) % 360, center, camera_distance),
        "head": (
            front_azimuth,
            (head_low + head_high) / 2,
            max(
                (head_high - head_low)[2] * 2.5,
                (head_high - head_low)[:2].max() * 1.5,
                0.35,
            ),
        ),
    }
    for label, angle in (("head_profile", 90), ("head_threequarter", 35)):
        views[label] = ((front_azimuth + angle) % 360, *views["head"][1:])
    model.vis.global_.offwidth, model.vis.global_.offheight = SIZE_DESKTOP
    images: dict[str, str] = {}
    for width, height_px in (SIZE_DESKTOP, SIZE_PHONE):
        renderer = mujoco.Renderer(model, height_px, width)
        try:
            for label, (azimuth, lookat, distance) in views.items():
                if width == SIZE_PHONE[0] and label not in ("front", "head"):
                    continue
                model.geom_rgba[np.asarray(props, dtype=int), 3] = (
                    0 if label.startswith("head") else 1
                )
                camera = mujoco.MjvCamera()
                camera.lookat[:] = lookat
                if width == SIZE_PHONE[0] and label == "head":
                    distance = max(distance * 1.7, (head_high - head_low).max() * 2.8)
                camera.distance, camera.azimuth, camera.elevation = (
                    distance,
                    azimuth,
                    -10.0,
                )
                renderer.update_scene(data, camera=camera)
                path = out / f"{label}_{width}x{height_px}.png"
                iio.imwrite(path, renderer.render().copy())
                images[label + ("_phone" if width == SIZE_PHONE[0] else "")] = str(path)
        finally:
            renderer.close()
    return {
        "previews": images,
        "grounding_translation_m": grounding,
        "grounding_method": "lowest shoe-sole vertex to z=0; not a two-foot-contact claim",
        "rendered_geometry_height_m": height,
        "pose": "validated review coordinates"
        if coordinates is not None
        else "model default qpos",
        "motion_qualification": "not established by this renderer",
    }


def _selected_players(
    requested: tuple[str, ...], catalog: tuple[str, ...]
) -> tuple[str, ...]:
    """Expand catalog selections in order, preserving the legacy two-player alias."""
    if not requested:
        raise ValueError("Select at least one player")
    selected: dict[str, None] = {}
    for item in requested:
        expanded = catalog if item == "all" else PLAYERS if item == "both" else (item,)
        for player in expanded:
            if player not in catalog:
                raise ValueError(f"Unknown player {player!r}")
            selected[player] = None
    return tuple(selected)


def _parse_args(argv: list[str] | None, catalog: tuple[str, ...]) -> argparse.Namespace:
    """Parse export options and reject incompatible modes before any writes."""
    from src.shared.python.model_appearance.schema import CAP_STYLES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--player", nargs="+", choices=(*catalog, "both", "all"), default=("both",)
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--base-spec", type=Path, help="Export appearance on a base physics spec"
    )
    parser.add_argument(
        "--cap-style",
        choices=CAP_STYLES,
        help="Override only the exported appearance's cap style",
    )
    parser.add_argument(
        "--render-existing",
        action="store_true",
        help="Render existing output/player models",
    )
    parser.add_argument(
        "--pose-root", type=Path, help="Directory containing player/review_pose.json"
    )
    parser.add_argument(
        "--tiger-2000",
        action="store_true",
        help="Export the exact hash-pinned Tiger Woods 2000 model (no fallback)",
    )
    parser.add_argument(
        "--overlay-capture",
        type=Path,
        help="matched-swing-candidate-v1 .npz carrying the mocap/reference markers"
        " to sync the exported overlay against",
    )
    args = parser.parse_args(argv)
    if args.overlay_capture is not None and not args.tiger_2000:
        parser.error("--overlay-capture is only honoured by --tiger-2000")
    if args.tiger_2000 and (
        args.base_spec
        or args.cap_style
        or args.render_existing
        or set(args.player) - {TIGER_2000_PLAYER, "both"}
    ):
        parser.error(
            "--tiger-2000 exports only the pinned tiger_woods model; "
            "--base-spec/--cap-style/--render-existing/other players are forbidden"
        )
    if args.render_existing and args.base_spec:
        parser.error("--base-spec cannot be used with --render-existing")
    if args.render_existing and args.cap_style is not None:
        parser.error("--cap-style cannot be used with --render-existing")
    return args


def main(argv: list[str] | None = None) -> int:
    """Export or render selected player models with optional validated review poses."""
    from src.shared.python.model_appearance.player_models import (
        export_player,
        player_ids,
    )

    catalog = player_ids()
    args = _parse_args(argv, catalog)
    args.output.mkdir(parents=True, exist_ok=True)
    selected = (
        (TIGER_2000_PLAYER,)
        if args.tiger_2000
        else _selected_players(tuple(args.player), catalog)
    )
    items: list[dict[str, Any]] = []
    for player in selected:
        folder = args.output / player
        spec_path = folder / "model.json"
        if args.render_existing:
            xml = folder / "model.xml"
            if not xml.is_file() or not spec_path.is_file():
                raise FileNotFoundError(
                    f"existing model files are missing under {folder}"
                )
        elif args.tiger_2000:
            xml = export_tiger_2000(folder, overlay_capture=args.overlay_capture)
        else:
            xml = export_player(
                player, folder, base_spec=args.base_spec, cap_style=args.cap_style
            )
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        pose, values = None, None
        if args.pose_root:
            pose_path = args.pose_root / player / "review_pose.json"
            if not pose_path.is_file():
                raise FileNotFoundError(
                    f"review pose missing for {player}: {pose_path}"
                )
            pose = json.loads(pose_path.read_text(encoding="utf-8"))
            values = _validated_review_pose(pose, spec, xml.read_bytes())
        items.append(
            {
                "player": player,
                "folder": folder,
                "xml": xml,
                "spec": spec,
                "pose": pose,
                "pose_values": values,
            }
        )
    camera_distance = _common_camera_distance(items)
    for item in items:
        folder = item["folder"]
        modes = ("neutral", "address") if item["pose"] is not None else ("neutral",)
        renders = {}
        for mode in modes:
            coords = item["pose_values"] if mode == "address" else None
            receipt = _render(
                item["xml"],
                folder / f"previews/{mode}",
                item["spec"],
                coords,
                camera_distance,
            )
            if mode == "address":
                receipt["review_pose"] = {
                    k: item["pose"].get(k)
                    for k in (
                        "method",
                        "status",
                        "diagnostics",
                        "closure_pass",
                        "closure_threshold_m",
                        "closure_threshold_deg",
                    )
                }
                receipt["review_pose_source"] = f"{item['player']}/review_pose.json"
                receipt["hashes_matched"] = True
            receipt["camera_distance_m"] = camera_distance
            receipt["previews"] = {
                k: str(Path(v).relative_to(folder))
                for k, v in receipt["previews"].items()
            }
            renders[mode] = receipt
            (folder / f"previews/{mode}/preview_receipt.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
    if args.tiger_2000:
        report = json.loads(
            (items[0]["folder"] / "club_verification.json").read_text(encoding="utf-8")
        )
        return 0 if report["authentic"] else 3  # club not certified: fail closed
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
