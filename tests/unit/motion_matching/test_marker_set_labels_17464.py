"""Marker-set label translation for the body loaders (issue #17464).

The Starting Pose Matcher's body row offers display labels ("Anatomical 28",
"Lower body only", "Upper body only", "All markers"). A label is a string, and
a string is a sequence of characters, so passing one as ``marker_set`` asked
the loader for markers named ``A``, ``n``, ``a``... Both body loaders must
refuse a bare string, and the label vocabulary must resolve to marker names.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.motion_matching import AlignOptions, BodyTarget
from src.shared.python.motion_matching.load_body_target import load_body_target
from src.shared.python.motion_matching.loaders.body_json import load_body_target_json
from src.shared.python.motion_matching.loaders.c3d_body import (
    ALL_MARKERS,
    BODY_MARKER_SETS,
    LOWER_BODY_MARKERS,
    UPPER_BODY_MARKERS,
    body_marker_set_from_label,
    canonical_body_marker_names,
    default_anatomical_marker_set,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DRIVER_C3D = REPO_ROOT / "data" / "C3D_TA_Driver.c3d"

pytestmark = [pytest.mark.unit]

_needs_driver = pytest.mark.skipif(
    not DRIVER_C3D.exists(),
    reason=f"reference C3D fixture not available at {DRIVER_C3D}",
)


def _opts() -> AlignOptions:
    return AlignOptions(
        sample_rate_hz=1000.0,
        simulation_time_s=0.3,
        time_alignment="impact",
        impact_target_t_s=0.25,
    )


def _file_marker_labels() -> tuple[str, ...]:
    """Every point label present in the reference driver capture."""
    from src.shared.python.sidekick.lab.bio.c3d_reader import C3DDataReader

    metadata = C3DDataReader(DRIVER_C3D).get_metadata()
    return tuple(metadata.marker_labels)


@pytest.fixture(scope="module")
def club_target() -> object:
    """Club target from the same capture: the panel's club+body flow."""
    from src.shared.python.motion_matching import load_club_target_c3d

    return load_club_target_c3d(DRIVER_C3D, _opts())


# --------------------------------------------------------------------------- #
# The label vocabulary                                                       #
# --------------------------------------------------------------------------- #


def test_region_presets_partition_the_anatomical_set():
    """Lower + upper body are disjoint and together cover the default set."""
    anatomical = default_anatomical_marker_set()
    assert set(LOWER_BODY_MARKERS).isdisjoint(UPPER_BODY_MARKERS)
    assert set(LOWER_BODY_MARKERS) | set(UPPER_BODY_MARKERS) == set(anatomical)
    assert set(LOWER_BODY_MARKERS) <= set(canonical_body_marker_names())
    assert set(UPPER_BODY_MARKERS) <= set(canonical_body_marker_names())


def test_labels_are_the_combo_vocabulary():
    """The map's keys are exactly the labels the panel's combo offers."""
    from src.tools.starting_pose_matcher.session_schema import (
        DEFAULT_BODY_MARKER_SETS,
    )

    assert tuple(BODY_MARKER_SETS) == DEFAULT_BODY_MARKER_SETS


def test_anatomical_label_resolves_to_the_default_set():
    assert (
        body_marker_set_from_label("Anatomical 28") == default_anatomical_marker_set()
    )


def test_all_markers_label_is_the_sentinel():
    assert body_marker_set_from_label("All markers") is ALL_MARKERS


def test_unknown_label_is_refused():
    with pytest.raises(ValueError, match="Unknown body marker-set label"):
        body_marker_set_from_label("Neck only")


# --------------------------------------------------------------------------- #
# A bare string is not a marker set                                          #
# --------------------------------------------------------------------------- #


def test_body_json_refuses_a_string_marker_set():
    """The guard runs before any file access, so a bad argument is not an I/O error."""
    with pytest.raises(TypeError, match="sequence of marker names"):
        load_body_target_json(
            Path("/nonexistent/body.json"), marker_set="Anatomical 28"
        )


@_needs_driver
def test_c3d_loader_refuses_a_string_marker_set():
    with pytest.raises(TypeError, match="sequence of marker names"):
        load_body_target(DRIVER_C3D, opts=_opts(), marker_set="Anatomical 28")


# --------------------------------------------------------------------------- #
# Every label loads the reference capture                                    #
# --------------------------------------------------------------------------- #


@_needs_driver
@pytest.mark.parametrize("label", tuple(BODY_MARKER_SETS))
def test_every_label_loads_the_driver_capture(label: str, club_target: object):
    """Each combo label reaches the loader as names and yields a BodyTarget.

    The impact clock comes from the club target, which is what the panel does
    whenever a club source is loaded. A body-only load of a wrist-free subset
    still needs a wrist marker for the kinematic-peak heuristic — a
    pre-existing limit of ``_align_to_own_clock``, unrelated to the label
    translation.
    """
    resolved = body_marker_set_from_label(label)
    target = load_body_target(
        DRIVER_C3D, opts=_opts(), marker_set=resolved, impact_source=club_target
    )

    assert isinstance(target, BodyTarget)
    if label == "All markers":
        assert target.marker_names == _file_marker_labels()
    else:
        assert target.marker_names == tuple(resolved)
    assert target.marker_names
