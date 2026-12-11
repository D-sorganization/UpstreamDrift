"""Pluggable per-finger clamp controller interface (HRG-GB7, #15131)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.shared.python.grip_contact.grip_force_limit import UNLIMITED
from src.shared.python.grip_control import (
    BuiltGrip,
    ConstantSqueezeController,
    ContactReading,
    ControllerObservation,
    FingerClampController,
    GripClampConfig,
    MappingSegmentForceProvider,
    MujocoFingerClampController,
    PdClosureController,
    SegmentCommand,
    SegmentStatus,
    create_finger_clamp_controller,
    registered_controller_names,
)
from src.shared.python.grip_spec.providers import resolve_grip_force_limits
from src.shared.python.grip_spec.types import GripSpec

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "src" / "shared" / "python" / "grip_control"
SEGMENTS = ("index", "middle", "thumb")
SPEC, GRIP = GripSpec(), BuiltGrip(segment_names=SEGMENTS)


def _obs() -> ControllerObservation:
    return ControllerObservation(closures={})


def _contacts(required: float) -> dict[str, ContactReading]:
    return dict.fromkeys(SEGMENTS, ContactReading(required_force_n=required))


def _finite(squeeze: float) -> ConstantSqueezeController:
    provider = MappingSegmentForceProvider(dict.fromkeys(SEGMENTS, 10.0))
    return ConstantSqueezeController(
        GripClampConfig(squeeze_force_n=squeeze, force_provider=provider)
    )


def test_controller_protocol_conformance() -> None:
    assert isinstance(
        ConstantSqueezeController(GripClampConfig()), FingerClampController
    )

    class DummyController:
        def reset(self, spec, built_grip) -> None:
            self._segments = built_grip.segment_names

        def command(self, state, contacts, t):
            return {s: SegmentCommand(1.0, 0.0) for s in self._segments}

        def status(self):
            return dict.fromkeys(self._segments, SegmentStatus.HELD)

    dummy = DummyController()
    assert isinstance(dummy, FingerClampController)
    dummy.reset(SPEC, GRIP)
    assert set(dummy.command(_obs(), _contacts(0.0), 0.0)) == set(SEGMENTS)
    assert set(dummy.status().values()) == {SegmentStatus.HELD}


def test_force_limit_read_from_provider_not_constants() -> None:
    """No numeric literal assigned as a force/limit in grip_control (0/1 bounds exempt)."""
    offenders: list[str] = []
    for path in sorted(PKG.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            elif isinstance(node, ast.keyword) and node.arg and node.value is not None:
                targets, value = [ast.Name(id=node.arg)], node.value
            else:
                continue
            if not isinstance(value, ast.Constant) or not isinstance(
                value.value, (int, float)
            ):
                continue
            if isinstance(value.value, bool) or value.value in (0.0, 1.0):
                continue
            for target in targets:
                if (
                    "force" in ast.unparse(target).lower()
                    or "limit" in ast.unparse(target).lower()
                ):
                    offenders.append(f"{path.name}: {ast.unparse(node)}")
    assert offenders == []


def test_unlimited_default_matches_legacy_behaviour() -> None:
    assert resolve_grip_force_limits(SPEC) == {"lead": UNLIMITED, "trail": UNLIMITED}
    controller = ConstantSqueezeController(GripClampConfig(squeeze_force_n=7.0))
    controller.reset(SPEC, GRIP)
    out = controller.command(_obs(), _contacts(0.0), 0.0)
    assert {s: c.actuation_n for s, c in out.items()} == dict.fromkeys(SEGMENTS, 7.0)


def test_segment_releases_when_required_force_exceeds_limit() -> None:
    controller = _finite(squeeze=50.0)
    controller.reset(SPEC, GRIP)
    held = controller.command(_obs(), _contacts(5.0), 0.0)
    assert all(c.actuation_n == 10.0 for c in held.values())  # clipped, never welded
    controller.command(_obs(), _contacts(20.0), 0.1)
    out = controller.command(_obs(), _contacts(20.0), 0.2)
    assert controller.status()["index"] == SegmentStatus.RELEASED
    assert out["index"].actuation_n == 0.0 and out["index"].target_closure == 0.0


def test_segment_holds_below_limit_with_hysteresis_no_chatter() -> None:
    controller = _finite(squeeze=5.0)
    controller.reset(SPEC, GRIP)
    for step, required in enumerate([9.0, 9.5, 8.0, 9.9, 0.0]):
        out = controller.command(_obs(), _contacts(required), step * 0.1)
        assert all(c.actuation_n == 5.0 for c in out.values())
    assert set(controller.status().values()) == {SegmentStatus.HELD}


def test_swap_controller_by_registry_name() -> None:
    assert {"constant_squeeze", "pd_closure", "impedance", "mujoco_pd"} <= set(
        registered_controller_names()
    )
    config = GripClampConfig(kp_n_per_unit_closure=4.0)
    assert isinstance(
        create_finger_clamp_controller("pd_closure", config), PdClosureController
    )
    assert isinstance(
        create_finger_clamp_controller("constant_squeeze", config),
        ConstantSqueezeController,
    )
    with pytest.raises(ValueError, match="unknown"):
        create_finger_clamp_controller("does_not_exist", config)


def test_unsupported_engine_raises() -> None:
    with pytest.raises(ValueError, match="simscape"):
        MujocoFingerClampController(GripClampConfig(), engine="simscape")
    controller = MujocoFingerClampController(GripClampConfig(kp_n_per_unit_closure=2.0))
    controller.reset(SPEC, GRIP)
    assert controller.actuator_force_range("index") == (0.0, float("inf"))

    class FakeModel:
        actuator_forcerange = [[0.0, 0.0] for _ in SEGMENTS]
        actuator_ctrlrange = [[0.0, 0.0] for _ in SEGMENTS]

    ids = dict(zip(SEGMENTS, range(len(SEGMENTS)), strict=True))
    ranges = controller.configure_actuators(FakeModel(), ids)
    assert ranges["index"] == (0.0, float("inf"))
