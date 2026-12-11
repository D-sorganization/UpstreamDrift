"""Pluggable per-finger clamp controller interface (HRG-GB7, #15131)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.shared.python.grip_contact.grip_force_limit import UNLIMITED
from src.shared.python.grip_spec.providers import resolve_grip_force_limits
from src.shared.python.grip_spec.types import GripSpec

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "src" / "shared" / "python" / "grip_control"
SEGMENTS = ("index", "middle", "thumb")


def _spec_and_grip():
    from src.shared.python.grip_control import BuiltGrip

    return GripSpec(), BuiltGrip(segment_names=SEGMENTS)


def _obs(closures=None):
    from src.shared.python.grip_control import ControllerObservation

    return ControllerObservation(closures=dict(closures or {}))


def _contacts(required: float):
    from src.shared.python.grip_control import ContactReading

    return {s: ContactReading(required_force_n=required) for s in SEGMENTS}


def test_controller_protocol_conformance() -> None:
    from src.shared.python.grip_control import (
        ConstantSqueezeController,
        FingerClampController,
        GripClampConfig,
        SegmentCommand,
        SegmentStatus,
    )

    controller = ConstantSqueezeController(GripClampConfig(squeeze_force_n=3.0))
    assert isinstance(controller, FingerClampController)

    class DummyController:
        def reset(self, spec, built_grip) -> None:
            self._segments = built_grip.segment_names

        def command(self, state, contacts, t):
            return {s: SegmentCommand(1.0, 0.0) for s in self._segments}

        def status(self):
            return {s: SegmentStatus.HELD for s in self._segments}

    dummy = DummyController()
    assert isinstance(dummy, FingerClampController)
    spec, grip = _spec_and_grip()
    dummy.reset(spec, grip)
    assert set(dummy.command(_obs(), _contacts(0.0), 0.0)) == set(SEGMENTS)
    assert set(dummy.status().values()) == {SegmentStatus.HELD}


def test_force_limit_read_from_provider_not_constants() -> None:
    """No numeric literal assigned/compared as a force or limit in grip_control."""
    offenders: list[str] = []
    for path in sorted(PKG.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets, value = list(node.targets), node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            elif isinstance(node, ast.keyword) and node.value is not None:
                if node.arg:
                    targets, value = [ast.Name(id=node.arg)], node.value
            if value is None or not isinstance(value, ast.Constant):
                continue
            if not isinstance(value.value, (int, float)) or isinstance(value.value, bool):
                continue
            for target in targets:
                name = ast.unparse(target).lower()
                if "force" in name or "limit" in name:
                    offenders.append(f"{path.name}: {ast.unparse(node)}")
    assert offenders == []


def test_unlimited_default_matches_legacy_behaviour() -> None:
    from src.shared.python.grip_control import (
        ConstantSqueezeController,
        GripClampConfig,
    )

    spec, grip = _spec_and_grip()
    assert resolve_grip_force_limits(spec) == {"lead": UNLIMITED, "trail": UNLIMITED}
    controller = ConstantSqueezeController(GripClampConfig(squeeze_force_n=7.0))
    controller.reset(spec, grip)
    out = controller.command(_obs(), _contacts(0.0), 0.0)
    assert {s: c.actuation_n for s, c in out.items()} == {s: 7.0 for s in SEGMENTS}


def test_segment_releases_when_required_force_exceeds_limit() -> None:
    from src.shared.python.grip_control import (
        ConstantSqueezeController,
        GripClampConfig,
        MappingSegmentForceProvider,
        SegmentStatus,
    )

    provider = MappingSegmentForceProvider({s: 10.0 for s in SEGMENTS})
    controller = ConstantSqueezeController(
        GripClampConfig(squeeze_force_n=50.0, force_provider=provider)
    )
    spec, grip = _spec_and_grip()
    controller.reset(spec, grip)
    held = controller.command(_obs(), _contacts(5.0), 0.0)
    assert all(c.actuation_n == 10.0 for c in held.values())  # clipped, not welded
    controller.command(_obs(), _contacts(20.0), 0.1)
    out = controller.command(_obs(), _contacts(20.0), 0.2)
    status = controller.status()
    assert status["index"] == SegmentStatus.RELEASED
    assert out["index"].actuation_n == 0.0
    assert out["index"].target_closure == 0.0


def test_segment_holds_below_limit_with_hysteresis_no_chatter() -> None:
    from src.shared.python.grip_control import (
        ConstantSqueezeController,
        GripClampConfig,
        MappingSegmentForceProvider,
        SegmentStatus,
    )

    provider = MappingSegmentForceProvider({s: 10.0 for s in SEGMENTS})
    controller = ConstantSqueezeController(
        GripClampConfig(squeeze_force_n=5.0, force_provider=provider)
    )
    spec, grip = _spec_and_grip()
    controller.reset(spec, grip)
    for step, required in enumerate([9.0, 9.5, 8.0, 9.9, 0.0]):
        out = controller.command(_obs(), _contacts(required), step * 0.1)
        assert all(c.actuation_n == 5.0 for c in out.values())
    assert set(controller.status().values()) == {SegmentStatus.HELD}


def test_swap_controller_by_registry_name() -> None:
    from src.shared.python.grip_control import (
        ConstantSqueezeController,
        GripClampConfig,
        PdClosureController,
        create_finger_clamp_controller,
        registered_controller_names,
    )

    assert {"constant_squeeze", "pd_closure", "impedance", "mujoco_pd"} <= set(
        registered_controller_names()
    )
    config = GripClampConfig(kp_n_per_unit_closure=4.0)
    pd = create_finger_clamp_controller("pd_closure", config)
    assert isinstance(pd, PdClosureController)
    const = create_finger_clamp_controller("constant_squeeze", config)
    assert isinstance(const, ConstantSqueezeController)
    with pytest.raises(ValueError, match="unknown"):
        create_finger_clamp_controller("does_not_exist", config)


def test_unsupported_engine_raises() -> None:
    from src.shared.python.grip_control import (
        GripClampConfig,
        MujocoFingerClampController,
    )

    with pytest.raises(ValueError, match="simscape"):
        MujocoFingerClampController(GripClampConfig(), engine="simscape")

    controller = MujocoFingerClampController(GripClampConfig(kp_n_per_unit_closure=2.0))
    spec, grip = _spec_and_grip()
    controller.reset(spec, grip)
    assert controller.actuator_force_range("index") == (0.0, float("inf"))

    class FakeModel:
        actuator_forcerange = [[0.0, 0.0] for _ in SEGMENTS]
        actuator_ctrlrange = [[0.0, 0.0] for _ in SEGMENTS]

    ranges = controller.configure_actuators(
        FakeModel(), {"index": 0, "middle": 1, "thumb": 2}
    )
    assert ranges["index"] == (0.0, float("inf"))
