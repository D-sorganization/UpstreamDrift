"""Export the inertia view of a fit bundle with MuJoCo forward kinematics (#18129).

python -m src.engines.physics_engines.mujoco.python.inertia_view_export BUNDLE OUT
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.body_part_viz.inertia_export import build_inertia_view
from src.shared.python.motion_matching.same_input.bundle import InputBundle


class MujocoBodyPoses:
    """World pose of every spec body frame from the compiled physics model."""

    def __init__(self, spec_bytes: bytes) -> None:
        options = {"neck_limits": False}
        native = NativeMujocoFullBodyModel(spec_bytes, **options)
        self.build_settings = {
            **options,
            "adapter": type(native).__name__,
            "representation": native.metadata["representation"],
            "mjcf_sha256": native.metadata["mjcf_sha256"],
            "kinematics": "mj_kinematics",
        }
        self.model, self.data = native.model, native.data
        self._address = [
            int(self.model.joint(name).qposadr[0]) for name in native.coordinate_order
        ]
        self._frames = {
            name: (self.model.body(name).id, offset)
            for name, offset in native.body_frames.items()
        }

    def __call__(self, configuration: np.ndarray) -> dict[str, np.ndarray]:
        """4x4 poses at one configuration in the spec coordinate order."""
        self.data.qpos[self._address] = configuration
        mujoco.mj_kinematics(self.model, self.data)
        poses = {}
        for name, (body, offset) in self._frames.items():
            pose = np.eye(4)
            pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
            pose[:3, 3] = self.data.xpos[body]
            poses[name] = pose @ offset
        return poses


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    """Export every ``--stride``-th reference state and pin the JSON/NPZ pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    options = parser.parse_args(argv)
    if options.stride < 1:
        parser.error("--stride must be at least 1")
    bundle_sha256 = _digest(options.bundle)
    bundle = InputBundle.load(options.bundle)
    if _digest(options.bundle) != bundle_sha256:
        raise ValueError("Bundle changed during export")
    ids = np.arange(0, len(bundle.reference_q), options.stride)
    poses = MujocoBodyPoses(bundle.spec_bytes)
    view = build_inertia_view(bundle.spec_bytes, bundle.reference_q[ids], poses, ids)
    # The only known source is the validated NPZ member. A path in user-supplied
    # metadata may refer to an earlier revision or disclose a local identity.
    view.document.update(
        spec_path=f"bundle:sha256:{bundle_sha256}#spec",
        engine="mujoco",
        engine_version=mujoco.mj_versionString(),
        build_settings={
            **poses.build_settings,
            "stride": options.stride,
            "dt_s": bundle.dt_s,
        },
    )
    view.write(options.out)
    with (options.out / "inertia_view.sha256").open("x", encoding="utf-8") as pins:
        for name in ("inertia_view.json", "inertia_view.npz"):
            pins.write(f"{_digest(options.out / name)}  {name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
