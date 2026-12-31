"""Verify the split-trunk inertia showcase before rendering (#18153)."""

from __future__ import annotations

import io
import json
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from scripts.check_inertia_view_parity import drawn_matrices
from src.engines.physics_engines.mujoco.python import inertia_view_export
from src.engines.physics_engines.mujoco.python.inertia_view_parity import (
    check_inertia_view,
    markdown_table,
)
from src.shared.python.body_part_viz.inertia_export import InertiaView
from src.shared.python.motion_matching.full_body_schema import (
    TRUNK_MOTION_NOTICE,
    trunk_motion_record,
)
from src.shared.python.motion_matching.same_input import InputBundle

_FILES = (
    "inertia_view.json",
    "inertia_view.npz",
    "inertia_view.sha256",
    "inertia_solids.csv",
)


def _replay(bundle_path: Path, export_dir: Path) -> tuple[InputBundle, InertiaView]:
    """Reproduce the entire export from one snapshot and use only checked bytes."""
    with TemporaryDirectory() as tmp:
        source, replay = Path(tmp) / "bundle.npz", Path(tmp) / "replay"
        source.write_bytes(bundle_path.read_bytes())
        bundle = InputBundle.load(source)
        spec = json.loads(bundle.spec_bytes)
        if spec.get("schema_version") != "full-body-v2" or not trunk_motion_record(
            spec
        ):
            raise ValueError(
                "Showcase requires a full-body-v2 trunk motion declaration"
            )
        if inertia_view_export.main([str(source), str(replay), "--stride", "1"]):
            raise ValueError("MuJoCo replay export failed")

        verified = {}
        for name in _FILES:
            data = (export_dir / name).read_bytes()
            if data != (replay / name).read_bytes():
                raise ValueError(f"{name} differs from the stride-1 MuJoCo export")
            verified[name] = data

    with np.load(io.BytesIO(verified["inertia_view.npz"]), allow_pickle=False) as poses:
        view = InertiaView(
            document=json.loads(verified["inertia_view.json"]),
            sample_ids=poses["sample_ids"],
            semi_axes_m=poses["semi_axes_m"],
            positions_m=poses["positions_m"],
            rotations=poses["rotations"],
            whole_body_com_m=poses["whole_body_com_m"],
        )
    return bundle, view


def verify(bundle_path: Path, export_dir: Path) -> tuple[InputBundle, InertiaView, str]:
    """Return the checked input, exported view and scoped Markdown parity report.

    The caller selects the public synthetic fixture. Verification binds every
    exported sample to that input and checks inertia at seeded synthetic poses.
    All replay files are temporary. The original bundle and export are read-only.

    Raises:
        ValueError: For an invalid bundle, mismatched export or failed parity.
    """
    try:
        bundle, view = _replay(bundle_path, export_dir)
    except (OSError, EOFError, BadZipFile, zlib.error, KeyError, TypeError) as exc:
        raise ValueError("Invalid or incomplete showcase bundle or export") from exc

    result = check_inertia_view(bundle.spec_bytes, drawn_matrices, samples=3, seed=0)
    if not result.passed or result.spec_sha256 != bundle.spec_sha256:
        raise ValueError("Inertia parity failed for the showcase specification")
    doc = view.document
    report = (
        "# Inertia Showcase Verification\n\n"
        f"- Spec locator `{doc['spec_path']}`\n"
        f"- Spec SHA-256 `{doc['spec_sha256']}`\n"
        f"- Trajectory SHA-256 `{doc['trajectory_sha256']}`\n"
        f"- MuJoCo runtime `{doc['engine_version']}`\n\n"
        f"{TRUNK_MOTION_NOTICE}. Source `{doc['trunk_motion']['source']}`. "
        "Markers do not resolve thorax motion relative to the pelvis.\n\n"
        f"All {doc['samples']} replay samples match a fresh stride-1 kinematic "
        "export. The segment and mass matrix checks below use "
        f"{result.matrix.samples} random poses (seed 0) from the same specification. "
        "They do not establish per-frame matrix parity or validate dynamics.\n\n"
        f"{markdown_table(result)}\n"
    )
    return bundle, view, report
