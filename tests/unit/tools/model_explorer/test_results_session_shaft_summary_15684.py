"""Red-first TDD tests: wire open-swing shaft summary into Model Explorer (#15684 F4).

Verifies that the Qt-free Model Explorer playback state (:class:`ResultsSession`)
and the panel header summary (:func:`spec_summary`) expose the open swing's shaft
``model``, ``flex`` and ``stiffness_scale`` via :mod:`shaft_summary` without
importing PyQt6 or MuJoCo, and fail closed under ``python -O``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.tools.model_explorer import golfer_playback
from src.tools.model_explorer.golfer_playback import spec_summary
from src.tools.model_explorer.pose_results import PoseFrameSource
from src.tools.model_explorer.results_session import ResultsSession
from src.tools.model_explorer.shaft_summary import (
    OpenSwingShaftSummary,
    default_shaft_summary_settings,
    format_shaft_label,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "results_playback"
MUJOCO_RECORD = FIXTURES / "mujoco_fit" / "dynamics_record.npz"
DRAKE_ROLLOUT = FIXTURES / "drake_rollout" / "closed_loop_drake.npz"
UNKNOWN_TEXT = default_shaft_summary_settings().unknown_text


def _pose_source(spec: dict[str, object], *, engine: str = "mujoco") -> PoseFrameSource:
    raw_coords = spec.get("coordinate_order", ["A", "B"])
    assert isinstance(raw_coords, list | tuple)
    coords = tuple(str(c) for c in raw_coords)
    spec_doc = dict(spec)
    spec_doc.setdefault("coordinate_order", list(coords))
    return PoseFrameSource(
        path=Path("runs/driver_match/dynamics_record.npz"),
        engine=engine,
        time_s=np.array([0.0, 0.01, 0.02], dtype=float),
        q=np.zeros((3, len(coords)), dtype=float),
        coordinate_order=coords,
        spec_bytes=json.dumps(spec_doc).encode("utf-8"),
    )


def _session_with_spec(spec: dict[str, object]) -> ResultsSession:
    pose = _pose_source(spec)
    return ResultsSession(pose.path, pose, pose.engine)


def test_results_session_exposes_chain_shaft_summary_and_label() -> None:
    """ResultsSession exposes model, flex and stiffness_scale without prepare_scene."""
    session = _session_with_spec(
        {
            "subject": {"name": "golfer_a"},
            "club": {
                "name": "driver",
                "shaft": {
                    "model": "chain",
                    "flex": "Stiff",
                    "stiffness_scale": 1.15,
                    "n_links": 6,
                },
            },
        }
    )

    summary = session.shaft_summary
    assert summary == OpenSwingShaftSummary("chain", "Stiff", 1.15)
    assert session.shaft_label == format_shaft_label(summary)
    assert session.shaft_label == "Shaft: chain | Flex: Stiff | Stiffness: 1.15x"


def test_results_session_omitted_shaft_is_rigid_with_unknown_flex_and_scale() -> None:
    """A club without a shaft record resolves to rigid and never guesses scale."""
    session = _session_with_spec({"club": {"name": "7iron"}})

    summary = session.shaft_summary
    assert summary == OpenSwingShaftSummary("rigid", None, None)
    assert (
        session.shaft_label
        == f"Shaft: rigid | Flex: {UNKNOWN_TEXT} | Stiffness: {UNKNOWN_TEXT}"
    )


def test_results_session_without_club_reports_all_unknown() -> None:
    """A minimal spec with no club record reports all three fields unknown."""
    session = _session_with_spec({})

    summary = session.shaft_summary
    assert summary == OpenSwingShaftSummary(None, None, None)
    assert (
        session.shaft_label
        == f"Shaft: {UNKNOWN_TEXT} | Flex: {UNKNOWN_TEXT} | Stiffness: {UNKNOWN_TEXT}"
    )


def test_results_session_marker_archive_has_no_shaft_summary(tmp_path: Path) -> None:
    """Marker-only archives carry no model specification, so shaft properties are None."""
    markers = tmp_path / "candidate.npz"
    np.savez(
        markers,
        time_s=np.array([0.0, 0.1]),
        q=np.zeros((2, 3)),
        markers_m=np.zeros((2, 1, 3)),
        target_m=np.zeros((2, 1, 3)),
    )
    session = ResultsSession.load(markers, "opensim")

    assert session.pose_source is None
    assert session.shaft_summary is None
    assert session.shaft_label is None


def test_results_session_caches_shaft_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated reads of shaft_summary do not re-parse spec_bytes."""
    session = _session_with_spec(
        {
            "club": {
                "name": "driver",
                "shaft": {"model": "chain", "flex": "Regular", "stiffness_scale": 1.0},
            }
        }
    )
    first = session.shaft_summary
    calls = 0

    def _counting_spec(_self: PoseFrameSource) -> dict[str, object]:
        nonlocal calls
        calls += 1
        raise AssertionError("shaft_summary must not re-parse spec_bytes")

    monkeypatch.setattr(PoseFrameSource, "spec", property(_counting_spec))
    second = session.shaft_summary
    assert second is first
    assert calls == 0


def test_results_session_fails_closed_on_malformed_stiffness_scale() -> None:
    """Malformed stiffness_scale raises PreconditionError on both properties."""
    session = _session_with_spec(
        {
            "club": {
                "name": "driver",
                "shaft": {
                    "model": "chain",
                    "flex": "Stiff",
                    "stiffness_scale": -0.5,
                },
            }
        }
    )
    with pytest.raises(PreconditionError):
        _ = session.shaft_summary
    with pytest.raises(PreconditionError):
        _ = session.shaft_label


def test_spec_summary_includes_formatted_shaft_label() -> None:
    """Panel header summary appends the canonical open-swing shaft label."""
    pose = _pose_source(
        {
            "subject": {"name": "tour_ref"},
            "club": {
                "name": "driver",
                "shaft": {
                    "model": "chain",
                    "flex": "X-Stiff",
                    "stiffness_scale": 1.25,
                },
            },
        }
    )

    text = spec_summary(pose)
    assert "3 samples" in text
    assert "club driver" in text
    assert "tour_ref" in text
    assert "Shaft: chain | Flex: X-Stiff | Stiffness: 1.25x" in text


def test_spec_summary_rejects_non_pose_source() -> None:
    """spec_summary fails closed with TypeError on non-PoseFrameSource input."""
    with pytest.raises(TypeError, match="PoseFrameSource"):
        spec_summary({"club": {"name": "driver"}})  # type: ignore[arg-type]


def test_spec_summary_fails_closed_on_malformed_stiffness_scale() -> None:
    """spec_summary propagates PreconditionError for malformed stiffness_scale."""
    pose = _pose_source(
        {
            "club": {
                "name": "driver",
                "shaft": {"model": "chain", "flex": "Stiff", "stiffness_scale": 0.0},
            }
        }
    )
    with pytest.raises(PreconditionError):
        spec_summary(pose)


def test_spec_summary_is_in_golfer_playback_all() -> None:
    """spec_summary is explicitly exported in golfer_playback.__all__."""
    assert "spec_summary" in golfer_playback.__all__


@pytest.mark.parametrize("fixture_path", [MUJOCO_RECORD, DRAKE_ROLLOUT])
def test_real_fixtures_expose_shaft_summary_and_spec_summary(
    fixture_path: Path,
) -> None:
    """Real datastore fixtures produce consistent shaft_summary, shaft_label and spec_summary."""
    session = ResultsSession.load(fixture_path)
    pose = session.pose_source
    assert pose is not None
    summary = session.shaft_summary
    assert isinstance(summary, OpenSwingShaftSummary)
    label = session.shaft_label
    assert label == format_shaft_label(summary)
    assert label in spec_summary(pose)


def test_headless_and_optimized_mode_without_pyqt() -> None:
    """Wiring and DbC guards hold under python -O with PyQt6 blocked."""
    repo_root = Path(__file__).resolve().parents[4]
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "sys.modules['PyQt6'] = None\n"
        "from src.shared.python.contracts import PreconditionError\n"
        "from src.tools.model_explorer.pose_results import PoseFrameSource\n"
        "from src.tools.model_explorer.results_session import ResultsSession\n"
        "from src.tools.model_explorer.golfer_playback import spec_summary\n"
        "good_spec = {'coordinate_order': ['A', 'B'], 'club': {'name': 'driver', "
        "'shaft': {'model': 'chain', 'flex': 'Stiff', 'stiffness_scale': 1.1}}}\n"
        "pose = PoseFrameSource(Path('x.npz'), 'mujoco', np.array([0.0, 0.1]), "
        "np.zeros((2, 2)), ('A', 'B'), json.dumps(good_spec).encode('utf-8'))\n"
        "session = ResultsSession(pose.path, pose, 'mujoco')\n"
        "expected = 'Shaft: chain | Flex: Stiff | Stiffness: 1.1x'\n"
        "if session.shaft_label != expected:\n"
        "    raise SystemExit(f'unexpected shaft_label: {session.shaft_label!r}')\n"
        "if expected not in spec_summary(pose):\n"
        "    raise SystemExit(f'missing shaft label in spec_summary: {spec_summary(pose)!r}')\n"
        "bad_spec = {'coordinate_order': ['A', 'B'], 'club': {'name': 'driver', "
        "'shaft': {'model': 'chain', 'flex': 'Stiff', 'stiffness_scale': -1.0}}}\n"
        "bad_pose = PoseFrameSource(Path('y.npz'), 'mujoco', np.array([0.0, 0.1]), "
        "np.zeros((2, 2)), ('A', 'B'), json.dumps(bad_spec).encode('utf-8'))\n"
        "try:\n"
        "    ResultsSession(bad_pose.path, bad_pose, 'mujoco').shaft_summary\n"
        "    raise SystemExit('expected PreconditionError')\n"
        "except PreconditionError:\n"
        "    pass\n"
        "try:\n"
        "    spec_summary('bad')\n"
        "    raise SystemExit('expected TypeError')\n"
        "except TypeError:\n"
        "    pass\n"
    )
    env = os.environ.copy()
    if sys.platform == "win32" and env.get("MUJOCO_GL") == "egl":
        env.pop("MUJOCO_GL", None)
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
