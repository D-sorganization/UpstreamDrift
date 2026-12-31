"""Discover Preset 10 from the installed catalog without a caller-built map."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from src.shared.python.fleet_render.adapters import InputSchemaError
from src.shared.python.fleet_render.preset_registry import PROJECT_ROOT, load_registry
from src.shared.python.showcase import preset10_ztcf_zvcf as ten

pytestmark = pytest.mark.unit
CATALOG = "src/config/render/presets/registry.json"


def test_default_catalog_discovers_canonical_4k_layout() -> None:
    row = load_registry().resolve(ten.PRESET_ID)
    from src.shared.python.fleet_render.preset10_registry import discover_preset10

    assert row.status == "canonical" and row.qc_profile == "showcase-10"
    spec = discover_preset10()
    assert spec == ten.build_preset10_spec()
    assert spec.video_filename == ten.VIDEO_FILENAME
    assert (spec.width, spec.height) == (3840, 2160)
    assert spec.blender_version == "5.1.0" and len(spec.panels) == 6


@pytest.mark.parametrize(
    "change",
    [
        "status",
        "source",
        "plate",
        "profile",
        "publisher",
        "scene",
        "descriptor",
        "layout",
        "redirect",
    ],
)
def test_discovery_rejects_drift(tmp_path: Path, change: str) -> None:
    from src.shared.python.fleet_render.preset10_registry import (
        DESCRIPTOR,
        discover_preset10,
    )

    catalog = tmp_path / CATALOG
    data = json.loads((PROJECT_ROOT / CATALOG).read_bytes())
    row = next(item for item in data["presets"] if item["preset_id"] == ten.PRESET_ID)
    data["presets"] = [row]
    publisher = "src/shared/python/showcase/_preset10_publish.py"
    scene = "src/shared/python/playback/parkland_fairway_scene.py"
    for path in (DESCRIPTOR, row["script_path"], publisher, scene):
        (tmp_path / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(PROJECT_ROOT / path, tmp_path / path)
    catalog.write_text(json.dumps(data))
    assert discover_preset10(tmp_path) == ten.build_preset10_spec()
    descriptor = tmp_path / DESCRIPTOR
    if change == "status":
        row["status"] = "verified"
    elif change == "profile":
        row["qc_profile"] = "showcase-07"
    elif change == "redirect":
        real = descriptor.with_suffix(".moved")
        descriptor.rename(real)
        try:
            descriptor.symlink_to(real)
        except OSError:
            if sys.platform != "win32":
                raise
            # File symlinks require privileges on some Windows hosts.
            descriptor.mkdir()
    elif change in {"publisher", "scene"}:
        (tmp_path / (scene if change == "scene" else publisher)).write_bytes(b"drift")
    elif change == "source":
        (tmp_path / row["script_path"]).write_bytes(b"changed")
    elif change == "plate":
        row["asset_locks"]["parkland_fairway"] = "0" * 64
    else:
        payload = json.loads(descriptor.read_bytes())
        descriptor.write_text(json.dumps(payload | {"width": 960}))
        if change == "layout":
            row["receipt_ref"]["sha256"] = hashlib.sha256(
                descriptor.read_bytes()
            ).hexdigest()
    catalog.write_text(json.dumps(data))
    with pytest.raises(InputSchemaError):
        discover_preset10(tmp_path)
