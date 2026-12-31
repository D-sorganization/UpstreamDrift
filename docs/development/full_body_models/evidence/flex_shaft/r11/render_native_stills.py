"""R11 (#12691) evidence: native impact-window stills of the chain shaft.

Each engine's own viewer (``src.tools.native_viewer_export``) draws that
engine's OWN rollout: the ``q`` that ``chain_deflection.py series`` saved for
it, never the bundle's MuJoCo reference. One call renders one engine and adds
it to the manifest, so engines that need separate environments share one
manifest; a series of another bundle is refused::

    PYTHONPATH=.:src python3 docs/development/full_body_models/evidence/\\
flex_shaft/r11/render_native_stills.py --bundle B.npz \\
        --series series_drake.npz --environment "shared Linux environment"

The viewers of Drake, Pinocchio and OpenSim draw asynchronously and can hand
back a blank, half-loaded or previous frame. Every sample is therefore
captured twice after a discarded warm-up frame (:func:`verified_stills`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(__file__).resolve().parent / "native_stills"
MANIFEST = "native_stills_manifest.json"
VIEW = "face_on"
SIZE_PX = (560, 420)
#: Late downswing, just before release and the sample nearest impact.
OFFSETS_S = (-0.07, -0.03, 0.0)
#: Capture checks: grey levels, and shares of all pixels.
MIN_STD_LEVELS = 10.0
CHANGED_LEVELS = 8
MAX_UNSTEADY_SHARE = 1e-3
MIN_MOVED_SHARE = 5e-3
DISTRIBUTIONS = (
    "mujoco",
    "drake",
    "pin",
    "opensim",
    "myosuite",
    "meshcat",
    "playwright",
    "numpy",
)
VIEWERS = {
    "mujoco": "mujoco.Renderer, offscreen EGL",
    "drake": "Drake MeshCat, captured in headless Chromium",
    "pinocchio": "Pinocchio MeshcatVisualizer, captured in headless Chromium",
    "opensim": "OpenSim simbody-visualizer, captured with xwd under Xvfb",
    "myosuite": "MyoSuite MJRenderer, offscreen EGL",
}


def _changed_share(a: np.ndarray, b: np.ndarray) -> float:
    """Share of pixels whose colour differs by more than ``CHANGED_LEVELS``."""
    difference = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float((difference > CHANGED_LEVELS).mean())


def verified_stills(captures: Sequence[np.ndarray]) -> list[np.ndarray]:
    """The second capture of every sample; ``captures[0]`` is the warm-up.

    ``captures`` is ``[warm-up, s0, s0, s1, s1, ...]``. Raises ``RuntimeError``
    for a blank picture, for two captures of one sample that differ (a viewer
    one frame behind, or still loading), and for a sample that looks like the
    one before it (a viewer that did not redraw).
    """
    if len(captures) < 3 or len(captures) % 2 == 0:
        raise ValueError("expected a warm-up frame and two captures per sample")
    kept: list[np.ndarray] = []
    for first, second in zip(captures[1::2], captures[2::2], strict=True):
        n = len(kept)
        if second.std() < MIN_STD_LEVELS:
            raise RuntimeError(f"sample {n}: blank picture")
        if _changed_share(first, second) > MAX_UNSTEADY_SHARE:
            raise RuntimeError(f"sample {n}: picture changed between two captures")
        if kept and _changed_share(kept[-1], second) < MIN_MOVED_SHARE:
            raise RuntimeError(f"sample {n}: same picture as the sample before")
        kept.append(second)
    return kept


def render(bundle_path: Path, run: dict[str, Any], rows: list[int]) -> list[np.ndarray]:
    """Verified stills of ``run``'s own rollout at its ``rows``."""
    from src.shared.python.motion_matching.same_input import InputBundle
    from src.tools.native_viewer_export.backends.registry import make_backend
    from src.tools.native_viewer_export.core import ExportSettings, SwingInput

    engine = str(run["engine"])
    backend = make_backend(engine)
    reason = backend.unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"{engine} viewer unavailable: {reason}")
    swing = SwingInput(
        InputBundle.load(bundle_path),
        np.asarray(run["q"], dtype=float),
        "capture-A",
        "Driver",
        engine,
        sample_times_s=tuple(float(t) for t in run["time_s"]),
    )
    settings = ExportSettings(
        views=(VIEW,),
        width=SIZE_PX[0],
        height=SIZE_PX[1],
        hud=False,
        overlays=False,
        ball=False,
        multiview=False,
    )
    order = [rows[0], *(row for row in rows for _ in range(2))]
    frames = backend.render(swing, settings, order, None)
    return verified_stills([np.asarray(tiles[VIEW]) for tiles in frames])


def _libraries() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in DISTRIBUTIONS:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def _bundle_entry(path: Path, digest: str) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
    return {
        "command": "scripts.same_input_bundle export --duration 1.330 --shaft-model chain",
        "sha256": digest,
        "note": "a local export, not the bundle of r11_chain_receipt.json: "
        "hashes and the last milliseconds before impact differ between exports",
        "dt_s": float(manifest["dt_s"]),
        "impact_split_time_s": float(manifest["provenance"]["impact_split_time_s"]),
    }


def _write_still(image: np.ndarray, path: Path) -> str:
    from PIL import Image

    Image.fromarray(image).save(path, optimize=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_engine(bundle: Path, series: Path, environment: str, out: Path) -> None:
    """Render one engine and add it to the manifest in ``out``."""
    with np.load(series) as data:
        run = {key: data[key] for key in data.files}
    engine = str(run["engine"])
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    if str(run["bundle_sha256"]) != digest:
        raise ValueError(f"{series} was not replayed from {bundle}")
    times = np.asarray(run["time_s"])
    rows = [int(np.argmin(np.abs(times - offset))) for offset in OFFSETS_S]
    samples = [
        {
            "index": int(run["first_index"]) + row,
            "time_from_impact_s": float(times[row]),
        }
        for row in rows
    ]
    path = out / MANIFEST
    document: dict[str, Any] = {
        "schema": "r11-chain-native-stills/v1",
        "issue": 12691,
        "method": "Every still is one engine's native viewer drawing that engine's "
        "own open-loop rollout of the bundle from 80 ms before impact. Pictures are "
        "unedited; deflection_m is the Clubhead displacement from the straight shaft "
        "in the club frame, by that engine's kinematics (chain_deflection.py).",
        "bundle": _bundle_entry(bundle, digest),
        "view": VIEW,
        "size_px": list(SIZE_PX),
        "samples": samples,
        "engines": {},
    }
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["bundle"] != document["bundle"] or previous["samples"] != samples:
            raise ValueError(f"{path} records another bundle or other samples")
        document["engines"] = previous["engines"]
    stills = render(bundle, run, rows)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for row, sample, image in zip(rows, samples, stills, strict=True):
        name = f"r11_{engine}_{VIEW}_{sample['index']}.png"
        entries.append(
            {
                "file": name,
                "sha256": _write_still(image, out / name),
                "index": sample["index"],
                "deflection_m": [float(v) for v in run["deflection_m"][row]],
                "shaft_q_rad": [float(v) for v in run["shaft_q"][row]],
            }
        )
    document["engines"][engine] = {
        "viewer": VIEWERS[engine],
        "environment": environment,
        "libraries": _libraries(),
        "bundle_sha256": digest,
        "max_coordinate_error_vs_reference_rad": float(run["max_coordinate_error_rad"]),
        "stills": entries,
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(engine, [e["file"] for e in entries])  # noqa: T201 - evidence progress


def main() -> None:
    """Command line: render one engine's stills and record them in the manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    add_engine(args.bundle, args.series, args.environment, args.out)


if __name__ == "__main__":
    main()
