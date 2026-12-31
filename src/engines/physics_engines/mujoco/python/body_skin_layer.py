"""MuJoCo translation of the skinned CC0 body: three native skins (#15299).

With ``subject.body_visual_backend`` set to ``skinned_cc0`` the appearance
layer leaves out the loft meshes of trunk, arms and legs and this module adds
one ``<deformable><skin>`` per layer (skin, shirt, trousers) instead. Each
skin vertex is a weighted blend of the model's own rigid bodies, so the
surface stays continuous over every joint. A skinned hand is rigid on the
club; the forearm's end is blended to the body that hand moves with, so the
wrist stays closed under the hand's cuff at any bend (``hand_binds``).

The stored skin is fitted to the subject's joint centres, which are read from
the model itself at the bind pose (``export_settings.json``: arms hanging),
dressed, and bound to the bodies (``model_appearance.body_skin_export``).
A skin is drawn only: no geom, no mass, no contact; ``nq``, the body tree,
masses and inertias are those of the loft model. ``seeded_rollout_digest`` and
``colliding_visual_geoms`` are the CI gate that keeps that claim true (WP-2,
``#15829``). A MuJoCo skin has no texture
coordinates and ignores its material's texture while meshes are multiplied by
it, so the skin material is written without one: forearm, neck, hands and
face then share one tone. Each garment skin wears its own plain copy of its
garment material in the attire's colour (``body_skin_attire``, #17211); the
textured library garment stays as it is for the geoms that share it. The
attire's collar and sleeve cuffs (``body_skin_trim``), its placket and buttons
(``body_skin_placket``) and its chest crest (``body_skin_crest``) are further
skins on the shirt's bones, its belt and buckle on the trousers', each in a
plain material of its own.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - construction only; parsing is defused
from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.model_appearance import body_skin_attire as attire
from src.shared.python.model_appearance import body_skin_crest as crest
from src.shared.python.model_appearance import body_skin_dress as dress
from src.shared.python.model_appearance import body_skin_export as export
from src.shared.python.model_appearance import body_skin_fit as fit
from src.shared.python.model_appearance import body_skin_period as period
from src.shared.python.model_appearance import body_skin_placket as placket
from src.shared.python.model_appearance import body_skin_pose as pose
from src.shared.python.model_appearance import body_skin_trim as trim
from src.shared.python.model_appearance import library
from src.shared.python.model_appearance.club_assembly import ClubAssembly
from src.shared.python.model_appearance.schema import AppearanceDocument

#: Layer -> the role whose garment (or bare skin) material it wears.
_WEARER = {"skin": None, "shirt": "thorax", "trousers": "thigh_l"}
_TEXTURE_KEYS = ("texture", "texrepeat", "texuniform")

#: Seconds of stock ``mj_step`` the WP-2 rollout gate digests (#15829).
ROLLOUT_SECONDS = 2.0
#: Seed and displacement scale of the seeded rest the gate rolls out from.
ROLLOUT_SEED = 7
ROLLOUT_NOISE = 0.02
#: Groups reserved for drawing: 1 = visual layer, 3 = marker spheres
#: (``visual_layer._MARKER_SPHERE_GROUP``). A group-0 geom is physics.
VISUAL_GEOM_GROUPS = (1, 3)


def _nums(values: Any, digits: int) -> str:
    return " ".join(format(float(v), f".{digits}g") for v in np.ravel(values))


def reference_frames(
    spec: Mapping[str, Any], coordinates: Mapping[str, float]
) -> dict[str, pose.Rigid]:
    """World pose of every model body at ``coordinates`` (others zero).

    Compiles the plain (no visuals) export of ``spec``; raises ``ValueError``
    for a coordinate the model does not have.
    """
    import mujoco

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    plain = {**spec, "subject": dict(spec.get("subject", {}))}
    plain["subject"].pop("body_visual_backend", None)
    model = mujoco.MjModel.from_xml_string(
        export_full_body_mjcf(json.dumps(plain).encode())[0]
    )
    data = mujoco.MjData(model)
    for name, value in coordinates.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:
            raise ValueError(f"the model has no coordinate {name!r}")
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)
    return {
        model.body(index).name: pose.Rigid(
            data.xmat[index].reshape(3, 3).copy(), data.xpos[index].copy()
        )
        for index in range(1, model.nbody)
    }


def _layer_material(
    doc: AppearanceDocument, roles: Mapping[str, str], layer: str
) -> str:
    wearer = _WEARER[layer]
    garment = None if wearer is None else library.garment_name_for(doc, roles[wearer])
    return garment or library.material_name_for(doc, roles["pelvis"])


def _untextured(root: ET.Element, name: str, rgba: tuple[float, ...]) -> None:
    """Drop the texture of material ``name`` and give its colour back to ``rgba``.

    A textured material is emitted with a white rgba (the texture carries the
    colour once); without the texture the colour must be written to rgba.
    """
    for material in root.iter("material"):
        if material.get("name") == name:
            for key in _TEXTURE_KEYS:
                material.attrib.pop(key, None)
            material.set("rgba", _nums(rgba, 6))


def _garment_cloth(
    root: ET.Element,
    material: str,
    layer: str,
    rgba: tuple[float, ...],
    shine: tuple[float, float] | None = None,
) -> str:
    """Add a plain copy of ``material`` named ``body_skin_<layer>_cloth``.

    The library garment stays as it is for the geoms that share it; the copy
    keeps its shading attributes, drops the texture and takes ``rgba``
    (#17211) and, if given, ``shine`` (specular, shininess).
    Precondition: ``material`` is defined under ``<asset>``.
    """
    for asset in root.iter("asset"):
        for node in asset.findall("material"):
            if node.get("name") == material:
                attrs = {k: v for k, v in node.attrib.items() if k not in _TEXTURE_KEYS}
                name = f"body_skin_{layer}_cloth"
                attrs |= {"name": name, "rgba": _nums(rgba, 6)}
                if shine is not None:
                    attrs |= {"specular": str(shine[0]), "shininess": str(shine[1])}
                asset.append(ET.Element("material", attrs))
                return name
    raise ValueError(f"no material {material!r} under <asset> to copy")


def _layer_rgba(
    doc: AppearanceDocument, spec: Mapping[str, Any], layer: str, library_name: str
) -> tuple[float, ...]:
    """Plain colour of ``layer``: bare skin as the document has it, else attire."""
    document = library.library_materials(doc)[library_name].rgba
    if layer == "skin":
        return document
    stock = library.MATERIALS.get(library_name)
    return attire.garment_rgba(
        attire.load_attire_settings(),
        spec.get("subject", {}).get("body_attire"),
        layer,
        document,
        None if stock is None else stock.rgba,
    )


def _material_rgba(root: ET.Element, name: str) -> tuple[float, ...]:
    """The rgba material ``name`` of ``root`` is written with."""
    node = next(m for m in root.iter("material") if m.get("name") == name)
    return tuple(float(v) for v in node.get("rgba", "").split())


def _shirt_trims(
    root: ET.Element,
    spec: Mapping[str, Any],
    layers: Mapping[str, dress.Layer],
    materials: Mapping[str, str],
    groups: tuple[str, ...],
) -> tuple[dress.Layer, dict[str, tuple[trim.Trim, str]]]:
    """The finished shirt and its trim rings with their plain materials.

    ``materials`` are the MJCF materials of ``layers``; each trim's is a copy
    of the shirt's in the trim's colour. Empty when the attire has no trim.
    """
    worn = spec.get("subject", {}).get("body_attire")
    settings = attire.load_attire_settings().worn_trim(worn)
    shirt = layers["shirt"]
    if settings is None:
        return shirt, {}
    cloth = materials["shirt"]
    shirt_rgba = _material_rgba(root, cloth)
    rings = trim.shirt_trims(shirt, layers["skin"], settings, groups)
    return trim.neckband_facing(shirt, rings["collar"].layer, settings), {
        name: (ring, _garment_cloth(root, cloth, name, settings.rgba(name, shirt_rgba)))
        for name, ring in rings.items()
    }


def _waist_belt(
    root: ET.Element, spec: Mapping[str, Any], trousers: dress.Layer, material: str
) -> dict[str, tuple[trim.Trim, str]]:
    """The attire's belt and buckle by name, each with the plain material it wears.

    ``material`` is the MJCF material of ``trousers``, copied in the belt's and
    the buckle's colours. Empty when the attire has no belt.
    """
    worn = spec.get("subject", {}).get("body_attire")
    settings = attire.load_attire_settings().worn_belt(worn)
    if settings is None:
        return {}
    shine = (settings.buckle_specular, settings.buckle_shininess)
    cloth = {
        "belt": _garment_cloth(root, material, "belt", settings.belt_rgba),
        "buckle": _garment_cloth(root, material, "buckle", settings.buckle_rgba, shine),
    }
    made = trim.waist_belt(trousers, settings)
    return {name: (ring, cloth[name]) for name, ring in made.items()}


def _shirt_pieces(
    root: ET.Element, spec: Mapping[str, Any], shirt: dress.Layer, material: str
) -> dict[str, tuple[trim.Trim, str]]:
    """The attire's placket, buttons and crest by name, each with its material.

    ``material`` is the MJCF material of ``shirt``, copied in each piece's
    colour. Empty when the attire has neither placket nor crest.
    """
    worn = spec.get("subject", {}).get("body_attire")
    settings = attire.load_attire_settings()
    front, badge = settings.worn_placket(worn), settings.worn_crest(worn)
    made: dict[str, tuple[trim.Trim, tuple[float, ...]]] = {}
    if front is not None:
        rgba = _material_rgba(root, material)
        for name, piece in placket.shirt_placket(shirt, front).items():
            made[name] = piece, front.rgba(name, rgba)
    if badge is not None:
        for name, piece in crest.shirt_crest(shirt, badge).items():
            made[name] = piece, badge.rgba(name)
    return {
        name: (piece, _garment_cloth(root, material, name, colour))
        for name, (piece, colour) in made.items()
    }


def _sock_ankles(elements: Mapping[str, ET.Element], material: str) -> None:
    """Draw the ankle stubs in the socks' ``material``.

    A stub (``foot.FootPart`` role ``ankle``) wears the trouser cloth, which the
    leg shows there only under long trousers; it is as wide as the ankle, so
    under a sock it would show through as a dark patch.
    """
    for body in elements.values():
        for geom in body.findall("geom"):
            if re.fullmatch(r"visual_vmesh_\d+_ankle\d+", geom.get("name", "")):
                geom.set("material", material)


def spec_turns(
    spec: Mapping[str, Any],
    roles: Mapping[str, str],
    frames: Mapping[str, pose.Rigid],
    coordinates: Mapping[str, float],
) -> dict[str, Any]:
    """Per role, the rotation from the model body's frame to the spec body's.

    The exporter re-frames bodies (the trail forearm is half a turn about its
    x axis from the spec's). ``frames`` are the model's at ``coordinates``.
    """
    from src.shared.python.model_appearance.skinned_body import spec_body_poses

    posed = spec_body_poses(spec, dict(coordinates))
    return {
        role: posed[body][:3, :3].T @ frames[role].rotation
        for role, body in roles.items()
    }


def wrist_rings(
    spec: Mapping[str, Any],
    club: ClubAssembly | None,
    roles: Mapping[str, str],
    binds: Mapping[str, pose.Rigid],
    turns: Mapping[str, Any],
) -> dict[str, fit.WristRing]:
    """Each skinned hand's wrist section in the fitted rest space, by side.

    ``turns`` are :func:`spec_turns`: the sections are in the spec's forearm
    frames. Empty unless the spec draws the skinned hands on a club.
    """
    from src.shared.python.model_appearance.skinned_wrist_sections import (
        forearm_wrist_sections,
    )

    sections = forearm_wrist_sections(spec, club)
    rings = {}
    for side, _ in fit.SIDES:
        section = sections.get(roles[f"forearm_{side}"])
        if section is not None:
            forearm = f"forearm_{side}"
            turn = binds[forearm].rotation @ turns[forearm].T
            rings[side] = fit.WristRing(
                section.half_width_m,
                section.half_depth_m,
                turn @ section.width_axis,
                turn @ section.centre_m,
            )
    return rings


def hand_binds(
    spec: Mapping[str, Any],
    club: ClubAssembly | None,
    roles: Mapping[str, str],
    binds: Mapping[str, pose.Rigid],
    turns: Mapping[str, Any],
    joints: Mapping[str, Any],
) -> dict[str, pose.Rigid]:
    """Bind pose, by side, of the body each skinned hand is rigid with.

    In the fitted rest space, on the wrist joint of ``joints``, turned as at
    the straight wrist the forearm's end is shaped at (``turns`` are
    :func:`spec_turns`); the forearm's end is blended to it
    (``export.blend_wrists``). Empty unless the spec draws the skinned hands
    on a club.
    """
    from src.shared.python.model_appearance.skinned_wrist_sections import (
        straight_hand_turns,
    )

    straight = straight_hand_turns(spec, club)
    hands = {}
    for side, _ in fit.SIDES:
        forearm, hand = f"forearm_{side}", f"hand_{side}"
        turn = straight.get(roles[forearm])
        if turn is not None:
            relative = turns[forearm].T @ turn @ turns[hand]
            wrist = np.asarray(joints[f"wrist_{side}"], float)
            hands[side] = pose.Rigid(binds[forearm].rotation @ relative, wrist)
    return hands


def attach_body_skin(
    root: ET.Element,
    elements: Mapping[str, ET.Element],
    material_for: Callable[[str], str],
    doc: AppearanceDocument,
    spec: Mapping[str, Any],
    club: ClubAssembly | None = None,
) -> dict[str, Any]:
    """Add the skin, shirt, trousers and trim skins to ``root``; returns a summary.

    ``elements`` are the exporter's MJCF bodies by spec name and
    ``material_for`` registers a library material and returns its MJCF name;
    with the skinned hands of ``club`` the forearms end in the hands' wrists.
    Postcondition: only ``<deformable>`` and material assets are added; an attire
    with socks also recolours the ankle stubs (:func:`_sock_ankles`).
    """
    settings, posing = export.load_export_settings(), pose.load_pose_settings()
    by_body = reference_frames(spec, settings.bind_pose)
    roles = export.body_roles(spec, {b: f.translation for b, f in by_body.items()})
    frames = {role: by_body[body] for role, body in roles.items()}
    skin = fit.load_body_skin()
    profile = spec.get("subject", {}).get("body_skin_profile")
    fitting = fit.load_fit_settings(profile=profile)
    fitted = fit.fit_body_skin(skin, export.subject_lengths(frames), fitting)
    fitted = fit.shape_body_build(fitted, doc.body_build)
    binds = export.bind_poses(frames, fitted)
    turns = spec_turns(spec, roles, frames, settings.bind_pose)
    rings = wrist_rings(spec, club, roles, binds, turns)
    fitted = fit.match_wrists(skin, fitted, rings, fitting)
    hands = hand_binds(spec, club, roles, binds, turns, fitted.joints)
    weights = pose.smooth_shoulder_weights(skin, fitted, posing)
    dressing = period.dress_for(spec)
    layers = dress.dress_skin(skin, fitted, weights, dressing)
    shares = export.group_shares(skin.groups, posing, settings)
    deformable = ET.SubElement(root, "deformable")
    summary: dict[str, Any] = {"bodies": roles, "bones": {}, "vertices": {}}
    summary["wrists_matched"] = sorted(rings)
    summary["wrists_blended"] = sorted(hands) if settings.wrist_blend_length_m else []
    materials = {}
    for name in layers:
        library_name = _layer_material(doc, roles, name)
        materials[name] = material_for(library_name)
        rgba = _layer_rgba(doc, spec, name, library_name)
        if name == "skin":
            _untextured(root, materials[name], rgba)
        else:
            materials[name] = _garment_cloth(root, materials[name], name, rgba)
    finished_shirt, trims = _shirt_trims(root, spec, layers, materials, skin.groups)
    trims |= _waist_belt(root, spec, layers["trousers"], materials["trousers"])
    trims |= _shirt_pieces(root, spec, layers["shirt"], materials["shirt"])
    trims |= period.attach_period_trims(
        root,
        spec,
        layers,
        materials,
        _garment_cloth,
        dress.bare_body(skin, fitted, weights, dressing),
    )
    if "socks" in trims:
        _sock_ankles(elements, trims["socks"][1])
    summary["trim_sources"] = {
        n: ring.source.tolist() for n, (ring, _) in trims.items()
    }
    drawn = {name: (layer, materials[name]) for name, layer in layers.items()}
    drawn["shirt"] = (finished_shirt, materials["shirt"])
    drawn |= {name: (ring.layer, material) for name, (ring, material) in trims.items()}
    for name, (layer, material) in drawn.items():
        node = ET.SubElement(
            deformable,
            "skin",
            name=f"body_skin_{name}",
            material=material,
            vertex=_nums(layer.vertices, 6),
            face=" ".join(str(int(i)) for i in layer.faces.ravel()),
        )
        bones = export.skin_bones(layer.weights, skin.groups, shares, binds, settings)
        bones = export.blend_wrists(bones, layer.vertices, binds, hands, settings)
        for bone in bones:
            x, y, z, w = Rotation.from_matrix(bone.bind.rotation).as_quat()
            ET.SubElement(
                node,
                "bone",
                body=str(elements[roles[bone.role]].get("name")),
                bindpos=_nums(bone.bind.translation, 9),
                bindquat=_nums((w, x, y, z), 9),
                vertid=" ".join(str(int(i)) for i in bone.vertex_ids),
                vertweight=_nums(bone.weights, 5),
            )
        summary["bones"][name] = len(bones)
        summary["vertices"][name] = len(layer.vertices)
    return summary


def posed_skin_layers(model: Any, data: Any) -> dict[str, tuple[Any, Any]]:
    """Vertices ``(N, 3)`` and faces ``(F, 3)`` of each skin at the pose in ``data``.

    The surface MuJoCo draws, from its own scene update; no renderer is needed.
    Precondition: ``mj_forward`` has run on ``data``. Raises ``ValueError`` for a
    model without a skin.
    """
    import mujoco

    if model.nskin == 0:
        raise ValueError("the model has no skin")
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + 1)
    mujoco.mjv_updateScene(
        model,
        data,
        mujoco.MjvOption(),
        mujoco.MjvPerturb(),
        mujoco.MjvCamera(),
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
    )
    flat = np.array(scene.skinvert, dtype=float).reshape(-1, 3)
    layers = {}
    for index in range(model.nskin):
        skin = model.skin(index)
        first, count = int(scene.skinvertadr[index]), int(scene.skinvertnum[index])
        face, faces = int(skin.faceadr[0]), int(skin.facenum[0])
        triangles = np.array(model.skin_face[face : face + faces], dtype=np.int64)
        layers[skin.name] = (flat[first : first + count], triangles)
    return layers


def seeded_rollout_digest(
    model: Any, *, seconds: float = ROLLOUT_SECONDS, seed: int = ROLLOUT_SEED
) -> str:
    """SHA-256 over the raw float bits of a fixed-seed ``seconds`` rollout.

    A seeded normal (scale ``ROLLOUT_NOISE``) displaces ``qpos``/``qvel`` at
    rest, the stock ``mj_step`` runs ``round(seconds / model.opt.timestep)``
    steps, and every step's ``qpos``, ``qvel``, ``qacc`` and ``cfrc_int`` go
    into the digest. One compile digests identically; a geom that brings the
    model mass, collisions or contacts changes it. Precondition: ``model`` is
    compiled. Raises: ``ValueError`` when the rollout stops being finite —
    hashing a blown-up state would hide the difference at the step it starts.
    """
    import mujoco

    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    data.qpos[:] = rng.normal(scale=ROLLOUT_NOISE, size=model.nq)
    data.qvel[:] = rng.normal(scale=ROLLOUT_NOISE, size=model.nv)
    digest = hashlib.sha256()
    for _ in range(max(1, int(round(seconds / model.opt.timestep)))):
        mujoco.mj_step(model, data)
        for array in (data.qpos, data.qvel, data.qacc, data.cfrc_int):
            if not np.isfinite(array).all():
                raise ValueError("a digested rollout must stay finite")
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def colliding_visual_geoms(model: Any, baseline_names: Collection[str]) -> list[str]:
    """Descriptors of geoms the appearance added that could reach the solver.

    A geom named already in the physics-only compile is pre-existing collision
    geometry and is skipped; everything the appearance layer adds must compile
    with ``contype`` and ``conaffinity`` zero inside a visual group. Every
    group is scanned, so a visual geom pushed into a physics group is
    reported even while its flags stay clean. Precondition: ``model`` is
    compiled; ``baseline_names`` are the physics-only compile's geom names.
    """
    offenders: list[str] = []
    for index in range(model.ngeom):
        name = model.geom(index).name
        if not name or name in baseline_names:
            continue
        group = int(model.geom_group[index])
        if group not in VISUAL_GEOM_GROUPS:
            offenders.append(f"{name} (group {group})")
        elif model.geom_contype[index] or model.geom_conaffinity[index]:
            offenders.append(name)
    return offenders


def polish_skin_normals(model: Any, scene: Any) -> None:
    """Soften faceted highlights in the render buffer after mjv_updateScene.

    Blend a quarter of the one-ring average into each body skin normal.
    MuJoCo regenerates these normals every frame. No changes to vertices,
    animation weights, simulation state or contact geometry.
    """
    from .body_skin_pieces import stitch_piece_normals

    pieces: dict[str, list[int]] = {}
    for i in range(model.nskin):
        name = model.skin(i).name
        if not name.startswith("body_skin_"):
            continue
        start, count = int(scene.skinvertadr[i]), int(scene.skinvertnum[i])
        if not count or start < 0:
            continue
        normals = scene.skinnormal.reshape(-1, 3)[start : start + count]
        first = int(model.skin_faceadr[i])
        faces = model.skin_face[first : first + model.skin_facenum[i]]
        total = np.zeros_like(normals)
        weights = np.zeros(count, dtype=int)
        for corner in range(3):
            index = faces[:, corner]
            np.add.at(total, index, normals[faces[:, (corner + 1) % 3]])
            np.add.at(total, index, normals[faces[:, (corner + 2) % 3]])
            np.add.at(weights, index, 2)
        blend = normals * 3 + total / np.maximum(weights[:, None], 1)
        length = np.linalg.norm(blend, axis=1, keepdims=True)
        np.divide(blend, length, out=normals, where=length > 0)
        garment, split, _ = name.partition("__seg")
        if split:
            pieces.setdefault(garment, []).extend(range(start, start + count))
    for indices in pieces.values():
        smooth = scene.skinnormal.reshape(-1, 3)[indices]
        stitch_piece_normals(smooth, model.skin_vert.reshape(-1, 3)[indices])
        scene.skinnormal.reshape(-1, 3)[indices] = smooth
