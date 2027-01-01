"""#16346 WP-2: the muscle ABI table and arities against the real OpenSim runtime.

The unit tests in ``tests/unit/engines/opensim/test_muscle_abi.py`` exercise
fakes of the binding surface.  This module is the native counterpart: it lives
under ``tests/opensim`` so the ``requires_opensim`` CI job collects it, and it
calls every ABI accessor on a real ``Millard2012EquilibriumMuscle`` so a wrong
arity surfaces as a failure instead of a mid-simulation ``TypeError``.
"""

from __future__ import annotations

import math

import pytest

from src.engines.physics_engines.opensim.python.muscle_abi import (
    MuscleAbiMember,
    muscle_activation,
    muscle_fiber_stiffness_along_tendon,
    muscle_ignores_tendon_compliance,
    muscle_tendon_force,
    muscle_tendon_stiffness,
    probe_opensim_muscle_abi,
    set_muscle_activation,
)
from tests.helpers.opensim_support import require_opensim

pytestmark = [pytest.mark.unit, pytest.mark.requires_opensim]


def _single_muscle_model(osim):  # type: ignore[no-untyped-def]
    model = osim.Model()
    body = osim.Body("segment", 1.0, osim.Vec3(0), osim.Inertia(0.02))
    model.addBody(body)
    joint = osim.PinJoint(
        "pin",
        model.getGround(),
        osim.Vec3(0),
        osim.Vec3(0),
        body,
        osim.Vec3(0),
        osim.Vec3(0),
    )
    model.addJoint(joint)
    muscle = osim.Millard2012EquilibriumMuscle("flexor", 10.0, 0.1, 0.2, 0.0)
    muscle.addNewPathPoint("origin", model.getGround(), osim.Vec3(0, 0.3, 0))
    muscle.addNewPathPoint("insertion", body, osim.Vec3(0))
    model.addForce(muscle)
    model.finalizeConnections()
    return model


def test_native_runtime_is_qualified_and_every_member_is_bound() -> None:
    osim = require_opensim()
    model = _single_muscle_model(osim)
    model.initSystem()

    report = probe_opensim_muscle_abi(osim, model)

    report.require_qualified()
    assert len(report.muscles) == 1
    assert report.muscles[0].muscle_name == "flexor"
    for member in MuscleAbiMember:
        assert report.muscles[0].supports(member), member


def test_native_accessors_use_the_binding_arities() -> None:
    osim = require_opensim()
    model = _single_muscle_model(osim)
    state = model.initSystem()
    muscle = model.getMuscles().get(0)

    set_muscle_activation(muscle, state, 0.5)
    model.equilibrateMuscles(state)
    model.realizeDynamics(state)

    assert 0.0 <= muscle_activation(muscle, state) <= 1.0
    assert math.isfinite(muscle_tendon_force(muscle, state))
    assert isinstance(muscle_ignores_tendon_compliance(muscle), bool)
    fiber = muscle_fiber_stiffness_along_tendon(muscle, state)
    tendon = muscle_tendon_stiffness(muscle, state)
    assert fiber is not None and math.isfinite(fiber)
    assert tendon is not None and math.isfinite(tendon)
