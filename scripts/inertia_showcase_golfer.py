"""The skin panel: the current golfer, rendered by the tracked Blender pipeline.

The model is posed by MuJoCo, exported with :class:`scripts.golfer.poses.Golfer`
and rendered by ``scripts/golfer/bl.py`` (Cycles). There is no fallback renderer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import TYPE_CHECKING

import mujoco as mj
import numpy as np

from src.shared.python.model_appearance.canonical_golfer_gate import (
    require_canonical_golfer,
)
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml

if TYPE_CHECKING:
    from scripts.golfer.poses import Golfer
    from scripts.inertia_showcase_render import Camera

KEY = "inertia"
SCENE = Path(__file__).resolve().parent / "golfer" / "bl.py"
SAMPLES = 36
SIZE = 640
# (Blender pane, clip label, camera azimuth in degrees). The renderer names its
# two panes ``fo`` and ``dtl``; here they carry the front and oblique cameras.
PANES = (("fo", "front", 90.0), ("dtl", "oblique", 32.0))


class Driver:
    """The kinematic driver :class:`Golfer` poses: the current model at sample u."""

    def __init__(self, bundle: InputBundle) -> None:
        require_canonical_golfer(json.loads(bundle.spec_bytes))
        xml, _ = build_scene_xml(bundle.spec_bytes)
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        self._address = [
            int(self.m.joint(name).qposadr[0]) for name in bundle.coordinate_order
        ]
        self._q = np.asarray(bundle.reference_q)
        self.kn, self.I = [0], len(self._q) - 1
        head = self.m.geom("visual_vmesh_10_head").id
        faces = []
        for u in range(len(self._q)):
            self.pose(u)
            faces.append(self.d.geom_xpos[head].copy())
        self.r = {"face": np.array(faces)}

    def pose(self, u: float) -> None:
        """Pose at fractional sample ``u`` (linear between the bundle samples)."""
        i = int(u)
        j = min(i + 1, len(self._q) - 1)
        self.d.qpos[self._address] = self._q[i] + (u - i) * (self._q[j] - self._q[i])
        mj.mj_forward(self.m, self.d)

    def val(self, array: np.ndarray, u: float) -> np.ndarray:
        """Row of ``array`` nearest to sample ``u``."""
        return array[int(round(u))]


def _stand_on_ground(actor: Golfer) -> None:
    """Lower the course origin to the soles (the model's origin is at the hips)."""
    actor.pose(0)
    m, d = actor.m, actor.d
    lowest = []
    for geom in actor.G:
        if "sole" in m.geom(geom).name:
            mesh = m.geom_dataid[geom]
            first, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            turn = d.geom_xmat[geom].reshape(3, 3)
            points = m.mesh_vert[first : first + count] @ turn.T + d.geom_xpos[geom]
            lowest.append(points[:, 2].min())
    if not lowest:
        raise ValueError("the golfer has no shoe soles to stand on")
    actor.O[2] = min(lowest)


def export_golfer(
    bundle: InputBundle, work: Path, cameras: Mapping[str, Camera]
) -> np.ndarray:
    """Write meshes, materials and timeline for every sample; return the origin.

    ``cameras`` are world-frame cameras keyed by pane. The Blender course frame
    has its origin at the returned world point. Raises ``ValueError`` for a
    deprecated golfer model or a failed hand seating or wrist pivot check.
    """
    from scripts.golfer.poses import RB, Golfer
    from scripts.showcase_frames.shaft import deform

    actor = Golfer(Driver(bundle), 0)
    samples = list(range(len(bundle.reference_q)))
    work.mkdir(parents=True, exist_ok=True)
    actor.audit(work / f"{KEY}.csv", samples)
    _stand_on_ground(actor)
    vertices, centres, turns = zip(*(actor.at(u) for u in samples), strict=True)
    static = actor.static()
    poses = {
        "V": np.array(vertices),
        "X": np.array(centres),
        "R": np.array(turns),
        "us": np.array(samples),
        "O": actor.O,
    }
    deform(static, poses)  # one continuous tube for the chain shaft (#18278)
    np.savez(work / f"mesh_{KEY}.npz", **poses)
    (work / f"static_{KEY}.json").write_text(json.dumps(static), encoding="utf-8")
    timeline = {
        "frames": [{"u": u, "ball": [0.0, 0.0, RB]} for u in samples],
        "keys": samples,
        "cam": {
            pane: {
                "eye": (camera.eye - actor.O).tolist(),
                "at": (camera.at - actor.O).tolist(),
                "fov": camera.fov_deg,
            }
            for pane, camera in cameras.items()
        },
        "pane": {pane: [SIZE, SIZE] for pane in cameras},
    }
    (work / f"tl_{KEY}.json").write_text(json.dumps(timeline), encoding="utf-8")
    return np.asarray(actor.O)


def find_blender(explicit: Path | None) -> Path:
    """``explicit``, then ``$BLENDER``, then ``PATH``; never another renderer."""
    found = explicit or os.environ.get("BLENDER") or shutil.which("blender")
    if not found or not Path(found).is_file():
        raise FileNotFoundError(
            "Blender not found; pass --blender. The golfer is not drawn by any "
            "other renderer."
        )
    return Path(found)


def render_golfer(
    blender: Path,
    work: Path,
    *,
    samples: int = SAMPLES,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> Path:
    """Render every timeline sample with Cycles and return the frame folder.

    Raises ``RuntimeError`` if Blender fails or any expected frame is absent.
    """
    command = [str(blender), "-b", "--factory-startup", "--python-exit-code", "1"]
    command += ["-P", str(SCENE), "--", str(work.resolve()), KEY, "full", str(samples)]
    code = (run or subprocess.run)(command, check=False).returncode
    if code:
        raise RuntimeError(f"Blender failed with exit code {code}")
    folder = work / f"fr_{KEY}"
    count = len(json.loads((work / f"tl_{KEY}.json").read_text("utf-8"))["frames"])
    absent = [
        path
        for pane, _, _ in PANES
        for i in range(count)
        if not (path := folder / pane / f"{i:05d}.png").is_file()
    ]
    if absent:
        raise RuntimeError(f"{len(absent)} golfer frame(s) missing: {absent[0]}")
    return folder
