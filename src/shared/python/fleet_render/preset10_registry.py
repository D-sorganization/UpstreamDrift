"""Discover the canonical 4K planner and check its installed input manifest."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from src.shared.python.showcase import preset10_ztcf_zvcf as ten

from .adapters import InputSchemaError
from .preset_registry import PROJECT_ROOT, load_registry, read_json

DESCRIPTOR = "src/config/render/presets/preset_10.json"
_PLANNER = "src/shared/python/showcase/preset10_ztcf_zvcf.py"


def _digest(path: Path) -> str:
    if path.resolve() != path or not path.is_file():
        raise InputSchemaError("Missing or redirected Preset 10 input")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_preset10(project_root: Path | None = None) -> ten.Preset10Spec:
    """Return the registered 4K layout only when the planner, scene and manifest agree.

    The catalog identifies the upstream planner. The trusted Blender host
    supplies its own execution script and is responsible for output QC.
    """
    from src.shared.python.playback.parkland_fairway_scene import (
        build_parkland_fairway_scene,
    )

    catalog = load_registry(PROJECT_ROOT if project_root is None else project_root)
    row = catalog.resolve(ten.PRESET_ID)
    ref = row.receipt_ref
    if (
        row.status != "canonical"
        or row.family != "showcase-10"
        or row.qc_profile != "showcase-10"
        or row.script_path != _PLANNER
        or row.runs
        or ref is None
        or ref.path != DESCRIPTOR
    ):
        raise InputSchemaError("Invalid Preset 10 registration")

    planner = catalog.root / row.script_path
    descriptor = catalog.root / ref.path
    sources = (
        planner,
        planner.with_name("_preset10_publish.py"),
        catalog.root / "src/shared/python/playback/parkland_fairway_scene.py",
    )
    try:
        locks = {path.name.removeprefix("_"): _digest(path) for path in sources}
        digest = _digest(descriptor)
    except (OSError, RuntimeError) as exc:
        raise InputSchemaError("Unreadable Preset 10 input") from exc
    spec = ten.register_preset10({})
    plate = build_parkland_fairway_scene()
    if (
        row.dependency_locks != locks
        or row.asset_locks != {spec.scene: plate.scene_sha256}
        or digest != ref.sha256
        or json.dumps(read_json(descriptor), sort_keys=True)
        != json.dumps(asdict(spec), sort_keys=True)
    ):
        raise InputSchemaError("Preset 10 input locks or layout differ")
    return spec
