"""Metadata-only labelling and the dynamics-consumption guard for URDF exports.

Issue #16349. Issue #16314 made :func:`write_urdf_subject` emit one
``<joint>`` per extra segment so the document is a single-root URDF, but
every emitted joint is ``type="fixed"`` with a zero origin. Drake and
Pinocchio therefore accept the file without complaint and assemble a
rigid, zero-degrees-of-freedom blob, so the failure moved from loud to
silent: the export is an anthropometric property sheet, not an
articulated model.

These tests pin the machine-readable label the writer must emit and the
guard a dynamics consumer calls before handing the file to an engine.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import defusedxml.ElementTree as DefusedET
import pytest

from anthropometrics import SubjectAnthropometrics
from anthropometrics.engine_adapters._urdf_io import (
    MODEL_KIND_DYNAMICS,
    MODEL_KIND_METADATA_ONLY,
    UD_NS,
    read_urdf_subject,
    require_dynamics_ready_urdf,
    urdf_dynamics_blockers,
    write_urdf_subject,
)

from ._assertions import assert_subjects_equal

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CROSS_ENGINE_GUIDE = (
    _REPO_ROOT / "docs" / "user_guide" / "anthropometrics" / "cross_engine.md"
)
_QUICKSTART_GUIDE = (
    _REPO_ROOT / "docs" / "user_guide" / "anthropometrics" / "quickstart.md"
)

# A URDF whose two links are joined by a revolute joint — i.e. a document
# that genuinely carries mobility. ``<axis>`` and ``<limits>`` are left at
# their URDF defaults because this package's guard classifies mobility
# from the declared joint type only; it never loads an engine.
_ARTICULATED_URDF = """<?xml version="1.0"?>
<robot name="arm">
  <link name="upper"><inertial><mass value="2"/></inertial></link>
  <link name="fore"><inertial><mass value="1"/></inertial></link>
  <joint name="elbow" type="revolute">
    <parent link="upper"/>
    <child link="fore"/>
    <origin xyz="0 0 0.3" rpy="0 0 0"/>
  </joint>
</robot>
"""


@pytest.fixture
def exported(tmp_path: Path, sixteen_segment_subject: SubjectAnthropometrics) -> Path:
    """A URDF written by this package from the 16-segment fixture."""
    path = tmp_path / "subject.urdf"
    write_urdf_subject(sixteen_segment_subject, path)
    return path


@pytest.fixture
def single_link_exported(
    tmp_path: Path, sixteen_segment_subject: SubjectAnthropometrics
) -> Path:
    """A degenerate export: one link, therefore no joints at all."""
    subject = replace(
        sixteen_segment_subject, segments=sixteen_segment_subject.segments[:1]
    )
    path = tmp_path / "single.urdf"
    write_urdf_subject(subject, path)
    return path


def _relabeled(path: Path, kind: str | None) -> Path:
    """Return a sibling file whose ``<ud:metadata>`` declares *kind*."""
    label = f'model_kind="{MODEL_KIND_METADATA_ONLY}"'
    text = path.read_text(encoding="utf-8")
    assert label in text, "writer must emit the metadata-only label"
    replacement = "" if kind is None else f'model_kind="{kind}"'
    out = path.with_name(f"relabeled-{path.name}")
    out.write_text(text.replace(label, replacement), encoding="utf-8")
    return out


def _with_joint_type(path: Path, joint_type: str) -> Path:
    """Return a sibling file with every ``<joint>`` re-typed."""
    text = path.read_text(encoding="utf-8")
    assert 'type="fixed"' in text, "writer chains segments with fixed joints"
    out = path.with_name(f"retyped-{path.name}")
    out.write_text(
        text.replace('type="fixed"', f'type="{joint_type}"'), encoding="utf-8"
    )
    return out


# --------------------------------------------------------------------------- #
# The label.                                                                  #
# --------------------------------------------------------------------------- #
def test_writer_declares_metadata_only_kind(exported: Path) -> None:
    meta = DefusedET.parse(str(exported)).getroot().find(f"{{{UD_NS}}}metadata")
    assert meta is not None
    assert meta.get("model_kind") == MODEL_KIND_METADATA_ONLY


def test_labelled_export_still_round_trips_losslessly(
    exported: Path, sixteen_segment_subject: SubjectAnthropometrics
) -> None:
    assert_subjects_equal(read_urdf_subject(exported), sixteen_segment_subject)


# --------------------------------------------------------------------------- #
# The guard.                                                                  #
# --------------------------------------------------------------------------- #
def test_guard_refuses_export_written_by_this_package(exported: Path) -> None:
    with pytest.raises(ValueError, match="metadata-only"):
        require_dynamics_ready_urdf(exported)


def test_blockers_name_the_label_and_the_missing_mobility(exported: Path) -> None:
    blockers = urdf_dynamics_blockers(exported)
    assert any(MODEL_KIND_METADATA_ONLY in reason for reason in blockers)
    assert any("movable" in reason for reason in blockers)


def test_jointless_document_is_not_dynamics_ready(single_link_exported: Path) -> None:
    reasons = urdf_dynamics_blockers(single_link_exported)
    assert any("movable" in reason for reason in reasons)


def test_unlabelled_legacy_export_defaults_to_metadata_only(
    tmp_path: Path, exported: Path
) -> None:
    legacy = _relabeled(exported, None)
    assert any("movable" in reason for reason in urdf_dynamics_blockers(legacy))
    # Absence of the label is not an error: files written before this
    # issue carry no model_kind and were never dynamics models either.
    assert_subjects_equal(read_urdf_subject(legacy), _reload_subject(exported))


def test_guard_accepts_document_with_a_movable_joint(tmp_path: Path) -> None:
    path = tmp_path / "arm.urdf"
    path.write_text(_ARTICULATED_URDF, encoding="utf-8")
    assert urdf_dynamics_blockers(path) == ()
    require_dynamics_ready_urdf(path)


def test_guard_rejects_a_non_urdf_root(tmp_path: Path) -> None:
    path = tmp_path / "not_robot.urdf"
    path.write_text('<?xml version="1.0"?><html/>', encoding="utf-8")
    with pytest.raises(ValueError, match="<robot>"):
        require_dynamics_ready_urdf(path)


def test_guard_propagates_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        require_dynamics_ready_urdf(tmp_path / "absent.urdf")


# --------------------------------------------------------------------------- #
# The reader enforces label / structure consistency.                          #
# --------------------------------------------------------------------------- #
def test_reader_rejects_unbacked_dynamics_claim(exported: Path) -> None:
    """``model_kind="dynamics"`` over a fixed-only chain must not read."""
    with pytest.raises(ValueError, match="movable"):
        read_urdf_subject(_relabeled(exported, MODEL_KIND_DYNAMICS))


def test_reader_accepts_dynamics_claim_backed_by_mobility(
    exported: Path, sixteen_segment_subject: SubjectAnthropometrics
) -> None:
    claimed = _with_joint_type(_relabeled(exported, MODEL_KIND_DYNAMICS), "revolute")
    assert_subjects_equal(read_urdf_subject(claimed), sixteen_segment_subject)


def test_reader_rejects_unknown_model_kind(exported: Path) -> None:
    with pytest.raises(ValueError, match="model_kind"):
        read_urdf_subject(_relabeled(exported, "rigid_body"))


def test_label_wins_over_movable_joints(exported: Path) -> None:
    """An author that labels the sheet metadata-only is believed."""
    articulated = _with_joint_type(exported, "revolute")
    reasons = urdf_dynamics_blockers(articulated)
    assert any(MODEL_KIND_METADATA_ONLY in reason for reason in reasons)


# --------------------------------------------------------------------------- #
# The published instructions must match the code.                             #
# --------------------------------------------------------------------------- #
def test_cross_engine_guide_gates_its_engine_examples() -> None:
    """The guide may no longer send users into an engine loader unguarded."""
    text = _CROSS_ENGINE_GUIDE.read_text(encoding="utf-8")
    assert "drop-in for any" not in text
    assert "without further massaging" not in text
    assert "require_dynamics_ready_urdf" in text
    assert "metadata-only" in text


def test_quickstart_stops_promising_a_loadable_engine_model() -> None:
    text = _QUICKSTART_GUIDE.read_text(encoding="utf-8")
    assert "engine can load" not in text
    assert "metadata only" in text.lower()


# --------------------------------------------------------------------------- #
# Helpers.                                                                    #
# --------------------------------------------------------------------------- #
def _reload_subject(path: Path) -> SubjectAnthropometrics:
    """Read *path* before mutation so the label alone is under test."""
    return read_urdf_subject(path)
