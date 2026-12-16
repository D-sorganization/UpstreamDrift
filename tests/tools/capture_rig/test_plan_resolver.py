"""Pure plan-resolver and resume tables for Simple mode (#16850).

A plan is selected only when exactly one built-in plan has the assigned view
set; anything else is a picker or a named blocker, never the nearest plan.
Every contract here must also hold under ``python -O``.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.tools.capture_rig.plan_resolver import (
    ANGLES,
    DEFAULT_CATALOG,
    PLAN_ID_KEY,
    BuiltinPlan,
    CameraAssignment,
    CameraHealth,
    CameraStatus,
    PlanCatalog,
    PlanResolution,
    PlanResolverError,
    ResolutionStatus,
    SavedSession,
    SimpleStep,
    choose_plan,
    resolve_plan,
    resume_step,
    stamp_plan_id,
)

pytestmark = pytest.mark.unit

FO, DTL, OH = ANGLES


def _untyped(value: Any) -> Any:
    """Pass a deliberately wrong-typed value to a contract under test."""
    return value


def _assign(**angles: str | None) -> tuple[CameraAssignment, ...]:
    return tuple(CameraAssignment(device, angle) for device, angle in angles.items())


def _twin_catalog() -> PlanCatalog:
    """Two plans share the FO + DTL view set, so neither may be auto-selected."""
    return PlanCatalog(
        (
            BuiltinPlan("fo_dtl_full", "Full swing", frozenset({FO, DTL})),
            BuiltinPlan("fo_dtl_impact", "Impact zone", frozenset({FO, DTL})),
            BuiltinPlan("three_view", "Three views", frozenset({FO, DTL, OH})),
        )
    )


# -- resolver table ---------------------------------------------------------------
@pytest.mark.parametrize(
    ("assignments", "expected_plan"),
    [
        (_assign(cam_a=FO, cam_b=DTL, cam_c=OH), "three_view"),
        (_assign(cam_a=FO, cam_b=DTL), "face_on_dtl"),
        (_assign(cam_b=DTL, cam_a=FO), "face_on_dtl"),
        (_assign(cam_a=DTL), "dtl_only"),
        (_assign(cam_c=FO), "face_on_only"),
    ],
)
def test_unique_view_set_auto_selects(
    assignments: tuple[CameraAssignment, ...], expected_plan: str
) -> None:
    result = resolve_plan(assignments)
    assert result.status is ResolutionStatus.SELECTED
    assert result.plan_id == expected_plan
    assert result.record_allowed is True
    assert result.reason == ""


def test_shared_view_set_offers_a_picker_and_blocks_record() -> None:
    result = resolve_plan(_assign(cam_a=FO, cam_b=DTL), _twin_catalog())
    assert result.status is ResolutionStatus.CHOOSE
    assert result.plan_id is None
    assert result.candidates == ("fo_dtl_full", "fo_dtl_impact")
    assert result.record_allowed is False
    assert "pick" in result.reason.lower()


@pytest.mark.parametrize(
    ("assignments", "named"),
    [
        (_assign(cam_a=DTL, cam_b=OH), ("cam_a", "cam_b", DTL, OH)),
        (_assign(cam_a=OH), ("cam_a", OH)),
        (_assign(cam_a=FO, cam_b=OH), ("cam_b", OH)),
    ],
)
def test_no_fitting_plan_names_the_assignment_and_never_picks_nearest(
    assignments: tuple[CameraAssignment, ...], named: tuple[str, ...]
) -> None:
    """DTL + OH is two cameras like FO + DTL, and OH alone is one camera like
    DTL alone: camera count must not pull in either of those plans."""
    result = resolve_plan(assignments)
    assert result.status is ResolutionStatus.BLOCKED
    assert result.plan_id is None
    assert result.candidates == ()
    assert result.record_allowed is False
    for text in named:
        assert text in result.reason, (text, result.reason)


def test_unassigned_camera_is_named() -> None:
    result = resolve_plan(_assign(cam_a=FO, cam_b=None))
    assert result.status is ResolutionStatus.BLOCKED
    assert "cam_b" in result.reason


def test_duplicate_angle_names_both_cameras() -> None:
    result = resolve_plan(_assign(cam_a=FO, cam_b=FO))
    assert result.status is ResolutionStatus.BLOCKED
    assert "cam_a" in result.reason and "cam_b" in result.reason
    assert FO in result.reason


def test_no_cameras_blocks() -> None:
    result = resolve_plan(())
    assert result.status is ResolutionStatus.BLOCKED
    assert result.reason


# -- picker ----------------------------------------------------------------------
def test_choosing_a_candidate_selects_it() -> None:
    pending = resolve_plan(_assign(cam_a=FO, cam_b=DTL), _twin_catalog())
    chosen = choose_plan(pending, "fo_dtl_impact")
    assert chosen.status is ResolutionStatus.SELECTED
    assert chosen.plan_id == "fo_dtl_impact"
    assert chosen.record_allowed is True


@pytest.mark.parametrize("plan_id", ["three_view", "nope", "", None, 3])
def test_choosing_a_non_candidate_raises(plan_id: Any) -> None:
    pending = resolve_plan(_assign(cam_a=FO, cam_b=DTL), _twin_catalog())
    with pytest.raises(PlanResolverError):
        choose_plan(pending, plan_id)


def test_choosing_from_a_blocked_resolution_raises() -> None:
    blocked = resolve_plan(_assign(cam_a=OH))
    with pytest.raises(PlanResolverError, match="picker"):
        choose_plan(blocked, "dtl_only")


# -- take metadata ---------------------------------------------------------------
def test_stamp_writes_plan_id_without_mutating_the_input() -> None:
    base = {"swing": "s1"}
    stamped = stamp_plan_id(base, resolve_plan(_assign(cam_a=FO, cam_b=DTL)))
    assert stamped == {"swing": "s1", PLAN_ID_KEY: "face_on_dtl"}
    assert base == {"swing": "s1"}


def test_stamp_refuses_an_unselected_plan() -> None:
    pending = resolve_plan(_assign(cam_a=FO, cam_b=DTL), _twin_catalog())
    with pytest.raises(PlanResolverError, match="selected"):
        stamp_plan_id({}, pending)


def test_stamp_refuses_to_overwrite_a_different_plan_id() -> None:
    selected = resolve_plan(_assign(cam_a=DTL))
    with pytest.raises(PlanResolverError, match=PLAN_ID_KEY):
        stamp_plan_id({PLAN_ID_KEY: "three_view"}, selected)


# -- contracts -------------------------------------------------------------------
@pytest.mark.parametrize(
    ("factory", "error"),
    [
        (lambda: CameraAssignment("cam_a", "XYZ"), PlanResolverError),
        (lambda: CameraAssignment("", FO), PlanResolverError),
        (lambda: CameraAssignment(" cam_a", FO), PlanResolverError),
        (lambda: CameraAssignment(_untyped(7), FO), TypeError),
        (lambda: BuiltinPlan("p", "P", frozenset()), PlanResolverError),
        (lambda: BuiltinPlan("p", "P", frozenset({"XYZ"})), PlanResolverError),
        (lambda: BuiltinPlan("p", "P", _untyped({FO})), TypeError),
        (lambda: PlanCatalog(()), PlanResolverError),
        (
            lambda: PlanCatalog(
                (
                    BuiltinPlan("p", "P", frozenset({FO})),
                    BuiltinPlan("p", "Q", frozenset({DTL})),
                )
            ),
            PlanResolverError,
        ),
        (
            lambda: PlanResolution(ResolutionStatus.SELECTED, None, (), ""),
            PlanResolverError,
        ),
        (
            lambda: PlanResolution(ResolutionStatus.BLOCKED, None, (), ""),
            PlanResolverError,
        ),
        (
            lambda: PlanResolution(ResolutionStatus.CHOOSE, None, ("a",), "x"),
            PlanResolverError,
        ),
    ],
)
def test_value_contracts_raise(factory: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        factory()


@pytest.mark.parametrize("bad", [None, "cam_a", [("cam_a", FO)], (("cam_a", FO),)])
def test_resolve_rejects_non_assignment_input(bad: Any) -> None:
    with pytest.raises(TypeError):
        resolve_plan(bad)


def test_resolve_rejects_a_repeated_device() -> None:
    assignments = (CameraAssignment("cam_a", FO), CameraAssignment("cam_a", DTL))
    with pytest.raises(PlanResolverError, match="cam_a"):
        resolve_plan(assignments)


def test_default_catalog_has_unique_view_sets() -> None:
    """The shipped catalog must never be ambiguous on its own."""
    sets = [plan.angles for plan in DEFAULT_CATALOG.plans]
    assert len(sets) == len(set(sets))


# -- resume ----------------------------------------------------------------------
def _saved() -> SavedSession:
    return SavedSession("three_view", _assign(cam_a=FO, cam_b=DTL, cam_c=OH))


def _status(
    health: dict[str, CameraHealth] | None = None,
    angles: dict[str, str | None] | None = None,
) -> tuple[CameraStatus, ...]:
    current = {"cam_a": FO, "cam_b": DTL, "cam_c": OH} | (angles or {})
    states = health or {}
    return tuple(
        CameraStatus(device, states.get(device, CameraHealth.LIVE), angle)
        for device, angle in current.items()
    )


def test_ready_cameras_resume_at_record() -> None:
    decision = resume_step(_saved(), _status())
    assert decision.step is SimpleStep.RECORD
    assert decision.resolution is not None
    assert decision.resolution.plan_id == "three_view"
    assert decision.reason == ""


@pytest.mark.parametrize(
    ("health", "angles", "named"),
    [
        ({"cam_b": CameraHealth.STALLED}, None, "cam_b"),
        ({"cam_c": CameraHealth.MISSING}, None, "cam_c"),
        (None, {"cam_a": DTL, "cam_b": FO}, "cam_a"),
        (None, {"cam_c": None}, "cam_c"),
    ],
)
def test_unready_cameras_resume_at_assign(
    health: dict[str, CameraHealth] | None,
    angles: dict[str, str | None] | None,
    named: str,
) -> None:
    decision = resume_step(_saved(), _status(health, angles))
    assert decision.step is SimpleStep.ASSIGN
    assert decision.resolution is None
    assert named in decision.reason


def test_absent_camera_resumes_at_assign() -> None:
    cameras = tuple(c for c in _status() if c.device_id != "cam_b")
    decision = resume_step(_saved(), cameras)
    assert decision.step is SimpleStep.ASSIGN
    assert "cam_b" in decision.reason


def test_extra_assigned_camera_resumes_at_assign() -> None:
    cameras = (*_status(), CameraStatus("cam_d", CameraHealth.LIVE, FO))
    decision = resume_step(_saved(), cameras)
    assert decision.step is SimpleStep.ASSIGN
    assert "cam_d" in decision.reason


def test_saved_plan_that_no_longer_fits_resumes_at_assign() -> None:
    saved = SavedSession("dtl_only", _assign(cam_a=FO, cam_b=DTL, cam_c=OH))
    decision = resume_step(saved, _status())
    assert decision.step is SimpleStep.ASSIGN
    assert "dtl_only" in decision.reason


def test_saved_picker_choice_is_kept_on_resume() -> None:
    saved = SavedSession("fo_dtl_impact", _assign(cam_a=FO, cam_b=DTL))
    cameras = tuple(c for c in _status() if c.device_id != "cam_c")
    decision = resume_step(saved, cameras, _twin_catalog())
    assert decision.step is SimpleStep.RECORD
    assert decision.resolution is not None
    assert decision.resolution.plan_id == "fo_dtl_impact"


@pytest.mark.parametrize("bad", [None, ("cam_a",), "x"])
def test_resume_rejects_non_status_input(bad: Any) -> None:
    with pytest.raises(TypeError):
        resume_step(_saved(), bad)


def test_steps_are_numbered_one_to_five() -> None:
    assert [step.value for step in SimpleStep] == list(range(1, len(SimpleStep) + 1))
    assert SimpleStep.RECORD.value == 4 and SimpleStep.ASSIGN.value == 2
