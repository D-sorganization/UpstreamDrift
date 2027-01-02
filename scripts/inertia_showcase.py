"""Reproduce the two-view public iron example with no external scene or capture.

Run python -m scripts.inertia_showcase all NEW_DIRECTORY, or run the three
stages build, verify and render in order. Each stage uses the same directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.inertia_showcase_render import render
from src.engines.physics_engines.mujoco.python import inertia_view_export
from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    refit_arms_to_club,
)
from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
)
from src.shared.python.motion_matching.de_leva_trunk import split_bundle
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.same_input import InputBundle

FIXTURE = "reference_spec:iron7"
FPS = 24


@lru_cache(maxsize=1)
def _golfer_pose() -> tuple[bytes, np.ndarray]:
    """The current-model 7-iron spec and arms refitted to close both hands."""
    document = reference_spec("iron7")
    zero = np.zeros(len(document["coordinate_order"]))
    arms = refit_arms_to_club(document, document, zero, hold_club=False).q
    return json.dumps(document).encode(), np.atleast_2d(arms)[0]


def example() -> InputBundle:
    """One periodic, synthetic rotation cycle with unmeasured joint efforts."""
    spec, arms = _golfer_pose()
    names = tuple(json.loads(spec)["coordinate_order"])
    t = np.arange(3 * FPS) / FPS
    w = 2 * np.pi / 3
    q = np.tile(arms, (len(t), 1))
    v = np.zeros_like(q)
    # Only rigid trunk and neck angles change. Leave both feet in place.
    for name, mean, amplitude, phase in (
        ("TorsoInput", 0.0, 0.45, 0.0),
        ("SpineInputY", 0.23, 0.09, np.pi / 2),
        ("SpineInputX", 0.0, -0.09, 0.0),
        ("NeckInputZ", 0.0, -0.24, 0.0),
    ):
        j = names.index(name)
        q[:, j] = mean + amplitude * np.sin(w * t + phase)
        v[:, j] = amplitude * w * np.cos(w * t + phase)
    return split_bundle(
        InputBundle(
            spec, names, 1 / FPS, q[0], v[0], np.zeros_like(q[1:]), q, v, "synthetic"
        )
    )


def require_example(bundle: InputBundle) -> None:
    """Reject relabelled captures, reordered poses or substituted model bytes."""
    public = example()
    if (
        bundle.spec_bytes != public.spec_bytes
        or bundle.manifest() != public.manifest()
        or bundle.target_q is not None
        or any(
            not np.array_equal(getattr(bundle, key), getattr(public, key))
            for key in ("reference_q", "reference_v", "q0", "v0", "efforts")
        )
    ):
        raise ValueError("Expected the synthetic public iron example")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    """Generate new artifacts only. Always re-verify before issuing a pass badge."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "verify", "render", "all"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--blender", type=Path, help="Blender executable")
    opts = parser.parse_args(argv)
    root: Path = opts.directory
    bundle_path = root / "iron7.npz"
    export = root / "inertia"
    if opts.stage in ("build", "all"):
        root.mkdir(parents=True, exist_ok=False)
        example().save(bundle_path)
        inertia_view_export.main([str(bundle_path), str(export)])
        if opts.stage == "build":
            return 0

    from scripts.inertia_showcase_verify import verify

    bundle, view, report = verify(bundle_path, export)
    require_example(bundle)
    parity = root / "parity.md"
    if parity.exists() or opts.stage == "render":
        if not parity.is_file() or parity.read_bytes() != report.encode():
            raise ValueError("Parity report does not match the current replay")
    else:
        with parity.open("xb") as file:
            file.write(report.encode())
    if opts.stage == "verify":
        return 0
    destination = root / "clips"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "clips"
        staged.mkdir()
        clips = render(bundle, view, root / "golfer", staged, opts.blender)
        for clip, settings in clips.values():
            manifest = clip.with_suffix(".json")
            record = {
                "schema": "inertia-showcase-v1",
                "fixture": FIXTURE,
                "fixture_sha256": bundle.provenance["source_spec_bytes_sha256"],
                "golfer_model": current_golfer_model().version,
                **{
                    key: view.document[key]
                    for key in (
                        "spec_path",
                        "spec_sha256",
                        "trajectory_sha256",
                        "engine",
                        "engine_version",
                        "build_settings",
                        "trunk_motion",
                    )
                },
                "qualification": "estimated, unvalidated",
                "parity": {
                    "result": "pass",
                    "report": "../parity.md",
                    "sha256": _sha(parity),
                },
                "renderer": settings,
                "sample_ids": view.sample_ids.tolist(),
                "time_s": (view.sample_ids * bundle.dt_s).tolist(),
                "clip": clip.name,
                "clip_sha256": _sha(clip),
            }
            with manifest.open("x", encoding="utf-8") as output:
                json.dump(record, output, indent=2, allow_nan=False)
        staged.rename(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
