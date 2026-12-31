"""Drake force/torque overlay source (FTO-11, #11296, ADR-0052).

Reads Drake's own output ports and emits an engine-agnostic
``ForceTorqueFrame``:

* ``JOINT_REACTION`` from ``plant.get_reaction_forces_output_port()``. Drake
  returns each entry as the spatial force applied *on the child body* by the
  joint, at the child frame ``Jc`` origin, expressed in the **Jc frame** (not
  world, contrary to the issue text; verified empirically with a tilted
  inverted pendulum). We rotate by ``R_WJc`` into world and use
  ``translational()`` as force and ``rotational()`` as torque. A hanging
  pendulum at rest reports ``+m*g`` along world +z on the link (pinned by the
  unit tests).
* ``JOINT_ACTUATOR`` from ``plant.get_net_actuation_output_port()`` for
  revolute actuated joints only: torque ``u * R_WJc @ axis`` at ``Jc``.
* ``CONTACT`` from ``plant.get_contact_results_output_port()``: point pairs
  (force on body B at ``contact_point()``, negative on A) and hydroelastic
  surfaces (``F_Ac_W()`` on body A at the surface centroid, negative on B).
* ground reaction (GCV-2, #11708): the contacts of foot bodies against bodies
  welded to the world, as ``contact:grf_*`` / ``free_moment_*`` /
  ``moment_com_*`` wrenches from the shared ground-reaction core, with the
  centre of mass from ``plant.CalcCenterOfMassPositionInWorld``.
* ``GRAVITY`` (opt-in): ``m*g`` at each body's centre of mass.

Note: for discrete-time plants Drake's reaction-force port reads zero until the
simulator has advanced at least one step; sample after stepping.

Unavailable data is omitted and listed in ``unavailable_labels``; it is never
reported as zero. The shared ``ForceTorqueFrame`` has no legend field, so the
list is exposed on the source.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from pydrake.geometry import SceneGraph
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import BodyIndex, RevoluteJoint
from pydrake.systems.framework import Context

from src.shared.python.biomechanics.foot_membership import foot_of_body
from src.shared.python.biomechanics.ground_reaction_wrenches import (
    ground_reaction_overlay,
)
from src.shared.python.body_part_viz.axial_loads import AxialLoadFrame
from src.shared.python.core.process_safety import narrow_catch
from src.shared.python.force_overlay import (
    ForceTorqueFrame,
    OverlayWrench,
    WrenchKind,
    axial_loads_from_reactions,
    joint_torque_wrench,
)
from src.shared.python.force_overlay.segment_axes import (
    segment_axes_from_joint_tree,
)
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)

__all__ = ["DrakeForceTorqueSource"]

_BAD_LABEL_CHARS = re.compile(r"[^A-Za-z0-9_.:-]")


# Dimensionless limits on surface tilt and relative height spread.
_PLANE_RTOL = 1e-9


class _ContactSide(NamedTuple):
    """Force on body at point, with a separate plane on its partner if level."""

    body: BodyIndex
    point: np.ndarray
    force: np.ndarray
    torque: np.ndarray | None
    partner: BodyIndex
    support_z: float | None


def _vertical_sign(normal: np.ndarray) -> int:
    """Return +1 or -1 for a vertical normal and 0 for an unusable plane."""
    if (
        normal.shape != (3,)
        or normal.dtype.kind not in "fiu"
        or not np.isfinite(normal).all()
    ):
        return 0
    if not np.isclose(np.linalg.norm(normal), 1.0, rtol=_PLANE_RTOL, atol=0):
        return 0
    z = float(normal[2])
    if not z or np.linalg.norm(normal[:2]) > _PLANE_RTOL * abs(z):
        return 0
    return 1 if z > 0 else -1


def _patch_sign(surface: Any, centroid: np.ndarray) -> int:
    """Check every face, including disconnected patches at different levels."""
    if not surface.num_faces():
        return 0
    sign = _vertical_sign(surface.face_normal(0))
    if not sign or any(
        _vertical_sign(surface.face_normal(i)) != sign
        for i in range(1, surface.num_faces())
    ):
        return 0
    mesh = surface.tri_mesh_W() if surface.is_triangle() else surface.poly_mesh_W()
    offsets = np.array(
        [mesh.vertex(i) - centroid for i in range(surface.num_vertices())]
    )
    if not offsets.size or not np.isfinite(offsets).all():
        return 0
    radius = np.linalg.norm(offsets, axis=1).max()
    return sign if np.abs(offsets[:, 2]).max() <= _PLANE_RTOL * radius else 0


def _common_height(entries: list[_ContactSide], com: np.ndarray) -> float | None:
    """Scale coplanarity by the contact lever arm, independent of world origin."""
    heights = [e.support_z for e in entries if e.support_z is not None]
    if not heights or len(heights) != len(entries) or not np.isfinite(heights).all():
        return None
    scale = max(float(np.linalg.norm(e.point - com)) for e in entries)
    if not np.isfinite(scale) or max(heights) - min(heights) > _PLANE_RTOL * scale:
        return None
    return heights[0]


def _vec(v: Any) -> tuple[float, float, float]:
    a = np.asarray(v, dtype=float).reshape(3)
    return (float(a[0]), float(a[1]), float(a[2]))


def _unique_names(items: Sequence[tuple[Any, str, str]]) -> dict[Any, str]:
    """Map key -> label-safe name, prefixing the model instance on collisions."""
    counts = Counter(name for _, name, _ in items)
    out: dict[Any, str] = {}
    for key, name, instance in items:
        full = name if counts[name] == 1 else f"{instance}.{name}"
        out[key] = _BAD_LABEL_CHARS.sub("_", full)
    return out


class DrakeForceTorqueSource:
    """Samples a finalized Drake plant into a ``ForceTorqueFrame``.

    Preconditions: ``plant`` is a finalized ``MultibodyPlant``; ``diagram`` (if
    given) contains the plant and its ``SceneGraph`` and supplies the contexts.
    """

    ENGINE = "drake"

    def __init__(self, plant: MultibodyPlant, diagram: Any = None) -> None:
        if not isinstance(plant, MultibodyPlant):
            raise TypeError("plant must be a pydrake MultibodyPlant")
        if not plant.is_finalized():
            raise ValueError("plant must be finalized before sampling")
        self._plant = plant
        self._scene_graph = self._find_scene_graph(diagram)
        self._joints = [plant.get_joint(i) for i in plant.GetJointIndices()]
        self._bodies = [plant.get_body(BodyIndex(i)) for i in range(plant.num_bodies())]
        self._body_names = _unique_names(
            [
                (b.index(), b.name(), plant.GetModelInstanceName(b.model_instance()))
                for b in self._bodies
            ]
        )
        self._joint_names = _unique_names(
            [
                (j.index(), j.name(), plant.GetModelInstanceName(j.model_instance()))
                for j in self._joints
            ]
        )
        self._unavailable: tuple[str, ...] = ()

    @staticmethod
    def _find_scene_graph(diagram: Any) -> SceneGraph | None:
        if diagram is None:
            return None
        for system in diagram.GetSystems():
            if isinstance(system, SceneGraph):
                return system
        return None

    @property
    def unavailable_labels(self) -> tuple[str, ...]:
        """Labels omitted by the most recent ``sample`` because unavailable."""
        return self._unavailable

    @property
    def body_labels(self) -> dict[Any, str]:
        """Copy of the ``BodyIndex`` -> segment label map used in axial loads."""
        return dict(self._body_names)

    # -- helpers -----------------------------------------------------------
    def _check_context(self, ctx: Any) -> None:
        if not isinstance(ctx, Context):
            raise TypeError("plant_context must be a pydrake Context")
        try:
            self._plant.GetPositions(ctx)
        except RuntimeError as exc:
            raise ValueError("plant_context does not belong to this plant") from exc

    def _body_name(self, body_index: Any) -> str:
        return self._body_names[body_index]

    def _reaction_wrenches(self, ctx: Context) -> list[OverlayWrench]:
        plant = self._plant
        reactions: Any = plant.get_reaction_forces_output_port().Eval(ctx)
        out: list[OverlayWrench] = []
        for joint in self._joints:
            sf = reactions[int(joint.index())]
            pose = plant.CalcRelativeTransform(
                ctx, plant.world_frame(), joint.frame_on_child()
            )
            rot = pose.rotation().matrix()
            point = pose.translation()
            out.append(
                OverlayWrench(
                    kind=WrenchKind.JOINT_REACTION,
                    label=f"joint_reaction:{self._joint_names[joint.index()]}",
                    body=self._body_name(joint.child_body().index()),
                    point_m=_vec(point),
                    force_n=_vec(rot @ np.asarray(sf.translational())),
                    torque_nm=_vec(rot @ np.asarray(sf.rotational())),
                    source="drake:reaction_forces_port",
                )
            )
        return out

    def _actuator_wrenches(self, ctx: Context) -> list[OverlayWrench]:
        plant = self._plant
        actuated = [
            plant.get_joint_actuator(i) for i in plant.GetJointActuatorIndices()
        ]
        actuated = [
            a
            for a in actuated
            if isinstance(a.joint(), RevoluteJoint) and a.num_inputs() == 1
        ]
        if not actuated:
            return []
        labels = [
            f"joint_actuator:{self._joint_names[a.joint().index()]}" for a in actuated
        ]
        if not plant.get_actuation_input_port().HasValue(ctx):
            self._unavailable += tuple(labels)
            return []
        with narrow_catch(RuntimeError, log_message="drake net actuation port"):
            net = np.asarray(plant.get_net_actuation_output_port().Eval(ctx))
            out: list[OverlayWrench] = []
            for actuator, label in zip(actuated, labels, strict=True):
                joint = actuator.joint()
                if not isinstance(joint, RevoluteJoint):
                    continue
                frame = joint.frame_on_child()
                pose = plant.CalcRelativeTransform(ctx, plant.world_frame(), frame)
                out.append(
                    joint_torque_wrench(
                        label,
                        self._body_name(joint.child_body().index()),
                        float(net[actuator.input_start()]),
                        np.asarray(pose.rotation().matrix())
                        @ np.asarray(joint.revolute_axis()),
                        _vec(pose.translation()),
                        "drake:net_actuation_port",
                    )
                )
            return out
        self._unavailable += tuple(labels)
        return []

    def _read_contact_results(self, ctx: Context) -> Any:
        """Evaluate the contact-results port (may raise ``RuntimeError``)."""
        return self._plant.get_contact_results_output_port().Eval(ctx)

    def _contact_entries(self, ctx: Context) -> list[_ContactSide]:
        """One world-frame wrench per contact side, or an empty list.

        ``partner`` is the other body of the pair.  An unreadable contact port
        is reported in ``unavailable_labels``.
        """
        plant = self._plant
        entries: list[_ContactSide] = []
        try:
            results = self._read_contact_results(ctx)
            for i in range(results.num_point_pair_contacts()):
                info = results.point_pair_contact_info(i)
                force = np.asarray(info.contact_force())
                point = info.contact_point()
                a, b = info.bodyA_index(), info.bodyB_index()
                # Force acts at C. The support plane passes through the
                # anchored witness rather than the penetration midpoint.
                pair = info.point_pair()
                sign = _vertical_sign(pair.nhat_BA_W)
                za = float(pair.p_WCa[2]) if sign < 0 else None
                zb = float(pair.p_WCb[2]) if sign > 0 else None
                entries.append(_ContactSide(b, point, force, None, a, za))
                entries.append(_ContactSide(a, point, -force, None, b, zb))
            n_hydro = results.num_hydroelastic_contacts()
            inspector = (
                self._scene_graph.model_inspector() if self._scene_graph else None
            )
            if n_hydro and inspector is None:
                self._unavailable += ("contact:hydroelastic",)
            if inspector is not None:
                for i in range(n_hydro):
                    info = results.hydroelastic_contact_info(i)
                    surface = info.contact_surface()
                    body_a = plant.GetBodyFromFrameId(
                        inspector.GetFrameId(surface.id_M())
                    )
                    body_b = plant.GetBodyFromFrameId(
                        inspector.GetFrameId(surface.id_N())
                    )
                    sf = info.F_Ac_W()
                    f, t = np.asarray(sf.translational()), np.asarray(sf.rotational())
                    centroid = surface.centroid()
                    a, b = body_a.index(), body_b.index()
                    # Drake orients the surface normal out of N into M.
                    sign = 0
                    if any(foot_of_body(self._body_name(idx)) for idx in (a, b)):
                        sign = _patch_sign(surface, centroid)
                    z = float(centroid[2])
                    entries.append(
                        _ContactSide(a, centroid, f, t, b, z if sign > 0 else None)
                    )
                    entries.append(
                        _ContactSide(b, centroid, -f, -t, a, z if sign < 0 else None)
                    )
        except RuntimeError:
            logger.warning(
                "Drake contact results unavailable (SceneGraph query port not "
                "connected or not evaluable); contact channel omitted"
            )
            self._unavailable += ("contact:results",)
            return []
        return entries

    def _contact_wrenches(
        self, ctx: Context, entries: list[_ContactSide] | None = None
    ) -> list[OverlayWrench]:
        world = self._plant.world_body().index()
        if entries is None:
            entries = self._contact_entries(ctx)
        out: list[OverlayWrench] = []
        for entry in entries:
            body = entry.body
            if body == world:
                continue
            out.append(
                OverlayWrench(
                    kind=WrenchKind.CONTACT,
                    label=f"contact:{self._body_name(body)}:{len(out)}",
                    body=self._body_name(body),
                    point_m=_vec(entry.point),
                    force_n=_vec(entry.force),
                    torque_nm=None if entry.torque is None else _vec(entry.torque),
                    source="drake:contact_results_port",
                )
            )
        return out

    def _ground_reaction_wrenches(
        self, ctx: Context, entries: list[_ContactSide]
    ) -> list[OverlayWrench]:
        """Per-foot and net GRF breakdown of contacts against anchored bodies (GCV-2).

        Ground is any body welded to the world (the world body itself or a
        static ground model); foot-on-club contacts are not ground reaction.
        """
        plant = self._plant
        anchored = {b.index() for b in plant.GetBodiesWeldedTo(plant.world_body())}
        feet: dict[str, list[_ContactSide]] = {}
        for entry in entries:
            if entry.partner not in anchored or entry.body in anchored:
                continue
            side = foot_of_body(self._body_name(entry.body))
            if side and np.any(entry.force):
                feet.setdefault(side, []).append(entry)
        if not feet:
            return []
        com = plant.CalcCenterOfMassPositionInWorld(ctx)

        def _overlay(group: list[_ContactSide], height: float) -> list[OverlayWrench]:
            return list(
                ground_reaction_overlay(
                    self._contact_wrenches(ctx, group),
                    com,
                    source="drake:contact_results_port",
                    ground_height_m=height,
                )
            )

        ground = [entry for group in feet.values() for entry in group]
        height = _common_height(ground, com)
        if height is not None:
            return _overlay(ground, height)

        # No common plane. Retain raw contacts and each independently
        # supported foot, without publishing a one-foot result as the net.
        self._unavailable += ("contact:support_plane",)
        out: list[OverlayWrench] = []
        for group in feet.values():
            height = _common_height(group, com)
            if height is not None:
                out.extend(
                    w for w in _overlay(group, height) if not w.label.endswith("_net")
                )
        return out

    def _gravity_wrenches(self, ctx: Context) -> list[OverlayWrench]:
        plant = self._plant
        g = np.asarray(plant.gravity_field().gravity_vector())
        out: list[OverlayWrench] = []
        for body in self._bodies:
            index = body.index()
            if index == plant.world_body().index() or body.get_mass(ctx) <= 0.0:
                continue
            com = plant.EvalBodyPoseInWorld(
                ctx, body
            ) @ body.CalcCenterOfMassInBodyFrame(ctx)
            out.append(
                OverlayWrench(
                    kind=WrenchKind.GRAVITY,
                    label=f"gravity:{self._body_name(index)}",
                    body=self._body_name(index),
                    point_m=_vec(com),
                    force_n=_vec(body.get_mass(ctx) * g),
                    source="drake:gravity_field",
                )
            )
        return out

    def _axial_loads(
        self, ctx: Context, reactions: list[OverlayWrench], time_s: float
    ) -> AxialLoadFrame | None:
        plant = self._plant
        origins: dict[str, np.ndarray] = {}
        body_of_joint: dict[str, str] = {}
        child_joint_of: dict[str, list[str]] = {}
        for joint in self._joints:
            name = self._joint_names[joint.index()]
            origins[name] = np.asarray(
                plant.CalcRelativeTransform(
                    ctx, plant.world_frame(), joint.frame_on_child()
                ).translation()
            )
            body_of_joint[name] = self._body_name(joint.child_body().index())
            parent = self._body_name(joint.parent_body().index())
            child_joint_of.setdefault(parent, []).append(name)
        axes, _ = segment_axes_from_joint_tree(origins, child_joint_of, body_of_joint)
        if not axes:
            return None
        reaction_frame = ForceTorqueFrame(
            time_s=time_s, engine=self.ENGINE, wrenches=tuple(reactions)
        )
        return axial_loads_from_reactions(
            reaction_frame, axes, "drake:joint_reaction_proximal"
        )

    # -- public API --------------------------------------------------------
    def sample(
        self, plant_context: Context, *, include_gravity: bool = False
    ) -> ForceTorqueFrame:
        """Return the overlay frame for ``plant_context``.

        Raises:
            TypeError: ``plant_context`` is not a pydrake ``Context``.
            ValueError: the context does not belong to this plant.

        Postconditions: every wrench is in world coordinates and applied *to*
        its body; actuator wrenches carry torque only; unavailable channels are
        omitted and named in ``unavailable_labels`` (never zero-filled); axial
        loads are tension-positive and only cover bodies with a single child
        joint.
        """
        self._check_context(plant_context)
        self._unavailable = ()
        time_s = float(plant_context.get_time())
        reactions = self._reaction_wrenches(plant_context)
        wrenches = list(reactions)
        wrenches += self._actuator_wrenches(plant_context)
        entries = self._contact_entries(plant_context)
        wrenches += self._contact_wrenches(plant_context, entries)
        wrenches += self._ground_reaction_wrenches(plant_context, entries)
        if include_gravity:
            wrenches += self._gravity_wrenches(plant_context)
        return ForceTorqueFrame(
            time_s=time_s,
            engine=self.ENGINE,
            wrenches=tuple(wrenches),
            axial_loads=self._axial_loads(plant_context, reactions, time_s),
        )
