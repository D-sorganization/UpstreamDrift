"""Analytic hand loads on the club for Preset 10 (#18012)."""

from dataclasses import replace
import json

import pytest

from src.shared.python.biomechanics.grip_wrench import HandWrench
from src.shared.python.biomechanics.grip_wrench_manifest import (
    AllocatedWrench,
    grip_wrench_manifest,
)
from src.shared.python.motion_matching.force_torque import SpatialWrench

pytestmark = pytest.mark.unit
ZERO = (0.0, 0.0, 0.0)


def _load(left_y, right_y, couple, solver="min_cancellation"):
    return AllocatedWrench(
        net=SpatialWrench(
            "world", ZERO, (0, left_y + right_y, 0), (0, 0, 2 * left_y + couple)
        ),
        left=HandWrench("L", (2, 0, 0), (0, left_y, 0), (0, 0, couple)),
        right=HandWrench("R", ZERO, (0, right_y, 0), ZERO),
        solver=solver,
    )


def _manifest(**changes):
    args = {
        "kind": "frame",
        "frame_index": 23,
        "grip_origin_m": (0.5, 0, 0),
        "release_axis": (0, 0, -2),
        "full": _load(4, -1, 3, "paired transducers"),
        "full_source": "measured",
        "ztcf_without_gravity": _load(2, 0, 1),
        "zvcf": _load(2, 0, 2),
        "gravity": _load(0, -1, 0),
        "force_tolerance_n": 1e-6,
        "moment_tolerance_nm": 1e-8,
    }
    return grip_wrench_manifest(**(args | changes))


@pytest.mark.parametrize("kind", ["frame", "still"])
def test_manifest_transports_every_term_and_labels_each_allocation(kind):
    record = json.loads(json.dumps(_manifest(kind=kind), allow_nan=False))
    assert (record["kind"], record["frame_index"]) == (kind, 23)
    assert record["grip_origin_m"] == [0.5, 0, 0]
    assert record["release_axis"] == [0, 0, -1]
    loads = record["loads"]
    actual = loads["full"]
    assert actual["force_n"] == [0, 3, 0]
    assert actual["moment_nm"] == [0, 0, 9.5]
    assert actual["force_moment_nm"] == [0, 0, 6.5]
    assert actual["free_couple_nm"] == [0, 0, 3]
    assert actual["release_moment_nm"] == -9.5
    assert actual["left"]["force_on_club_n"] == [0, 4, 0]
    assert actual["right"]["force_on_club_n"] == [0, -1, 0]
    assert actual["provenance"] == "measured actual"
    assert actual["solver"] == "paired transducers"
    assert loads["gravity"]["force_n"] == [0, -1, 0]
    assert loads["gravity"]["moment_nm"] == [0, 0, 0.5]
    assert loads["ztcf_without_gravity"]["release_moment_nm"] == -4
    for part in ("ztcf_without_gravity", "zvcf", "gravity"):
        assert loads[part]["provenance"] == "modeled counterfactual"
        assert loads[part]["solver"] == "min_cancellation"


def test_modeled_full_is_never_labeled_measured():
    m = _manifest(full_source="modeled", full=_load(4, -1, 3))
    assert m["loads"]["full"]["provenance"] == "modeled actual"


def test_gravity_cannot_be_included_twice():
    with pytest.raises(ValueError, match="decomposition.*force"):
        _manifest(ztcf_without_gravity=_load(2, -1, 1))


def test_independent_absolute_limits_after_transport():
    # A force offset with zero moment about the grip.
    extra = 5e-7
    shifted = _load(2, extra, 2 + 0.5 * extra)
    _manifest(zvcf=shifted)
    with pytest.raises(ValueError, match="decomposition.*force"):
        _manifest(zvcf=shifted, force_tolerance_n=1e-7, moment_tolerance_nm=1)
    with pytest.raises(ValueError, match="decomposition.*moment"):
        _manifest(zvcf=_load(2, 0, 2 + 1e-7), force_tolerance_n=1)


@pytest.mark.parametrize(
    "component", ["full", "ztcf_without_gravity", "zvcf", "gravity"]
)
def test_allocation_must_reconstruct_its_own_load(component):
    load = _load(2, 0, 2)
    broken = replace(load, right=replace(load.right, torque_on_club_nm=(0, 1, 0)))
    with pytest.raises(ValueError, match=f"{component}.*moment"):
        _manifest(**{component: broken})


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1, True])
@pytest.mark.parametrize("key", ["force_tolerance_n", "moment_tolerance_nm"])
def test_invalid_limits_do_not_disable_closure(key, bad):
    with pytest.raises(ValueError, match="tolerance"):
        _manifest(**{key: bad})


@pytest.mark.parametrize(
    "override",
    [
        {"solver": "  "},
        {"solver": None},
        {"right": HandWrench("R", ZERO, ZERO, None)},
        {"right": HandWrench("R", (0, 1, 0), ZERO, ZERO)},
        {"net": SpatialWrench("club", ZERO, (0, 2, 0), (0, 0, 6))},
        {"net": SpatialWrench("world", ZERO, (0, 2, 0), (0, 0, 6), units={})},
        {
            "net": SpatialWrench(
                "world", ZERO, (0, 2, 0), (0, 0, 6), direction_convention="reaction"
            )
        },
    ],
)
def test_incomplete_or_incompatible_allocation_refused(override):
    with pytest.raises(ValueError):
        _manifest(zvcf=replace(_load(2, 0, 2), **override))


@pytest.mark.parametrize(
    "override",
    [
        {"release_axis": ZERO},
        {"release_axis": (1, 2, 3, 4)},
        {"full_source": "unknown"},
        {"kind": ""},
        {"frame_index": -1},
    ],
)
def test_manifest_requires_identified_sample_and_axis(override):
    with pytest.raises(ValueError):
        _manifest(**override)


def test_force_moment_survives_rounding_of_a_much_larger_free_couple():
    record = _manifest(full=_load(4, -1, 1e18), zvcf=_load(2, 0, 1e18))
    assert record["loads"]["full"]["force_moment_nm"] == (0, 0, 6.5)


@pytest.mark.parametrize("missing", ["left", "right", "net"])
def test_missing_measurement_is_a_contract_error(missing):
    with pytest.raises(ValueError, match="requires"):
        _manifest(full=replace(_load(4, -1, 3), **{missing: None}))
