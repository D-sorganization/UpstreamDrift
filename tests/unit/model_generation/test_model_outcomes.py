"""Public editing, library persistence and conversion outcomes (#18261)."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.model_generation.converters.simscape import (
    SimscapeToURDFConverter,
)
from src.shared.python.model_generation.core.types import Origin
from src.shared.python.model_generation.editor import FrankensteinEditor
from src.shared.python.model_generation.library.model_library import (
    LibraryConfig,
    ModelFormat,
    ModelLibrary,
)

pytestmark = pytest.mark.unit
ROBOT = """<robot name="test"><link name="a"/><link name="b"/>
<joint name="ab" type="continuous"><parent link="a"/><child link="b"/>
<origin xyz="1 2 3"/><axis xyz="1 0 0"/></joint></robot>"""


@pytest.mark.parametrize(
    "bad",
    [
        {"axis": (0, 1)},
        {"axis": (True, 0, 0)},
        {"axis": (0, float("nan"), 1)},
        {"axis": (0, float("inf"), 0)},
        {"axis": (0, 1, 10**400)},
        {"axis": (0, 1, 0), "limits": "bad"},
        {"dynamics": None},
        {"joint_type": "invalid"},
    ],
)
def test_rejected_multifield_edit_preserves_model_and_redo(bad: dict[str, Any]) -> None:
    editor = FrankensteinEditor()
    editor.load_model("r", ROBOT)
    before = editor.export_model("r")
    assert editor.modify_joint("r", "ab", axis=(0, 1, 0))
    changed = editor.export_model("r")
    assert changed != before and editor.undo()
    assert not editor.modify_joint("r", "ab", origin=Origin(xyz=(2, 3, 4)), **bad)
    assert editor.export_model("r") == before
    assert editor.redo()
    assert editor.export_model("r") == changed


@pytest.mark.parametrize(
    "fmt,xml",
    [
        (
            ModelFormat.MJCF,
            '<mujoco model="test"><worldbody><body name="ball"><geom type="sphere" size="0.2" mass="1"/></body></worldbody></mujoco>',
        ),
        (ModelFormat.URDF, ROBOT),
    ],
)
def test_editable_copy_reopens_with_indexed_format(
    tmp_path: Path, fmt: ModelFormat, xml: str
) -> None:
    source = tmp_path / "input.xml"
    source.write_text(xml, encoding="utf-8")
    config = LibraryConfig(
        cache_dir=tmp_path / "cache", index_file=tmp_path / "index.json"
    )
    entry = {
        "id": "source",
        "name": "Source",
        "source": "local",
        "model_format": fmt.value,
        "urdf_path": str(source),
        "is_cached": True,
    }
    config.index_file.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")
    library = ModelLibrary(config)
    assert library.load_model("source") is not None
    copy = library.create_editable_copy("source", new_name="Variant")
    assert (
        copy and copy.urdf_path and copy.urdf_path.read_bytes() == source.read_bytes()
    )
    saved = ModelLibrary(config)
    reopened = saved.get_model(copy.id)
    assert reopened and reopened.model_format == fmt
    assert saved.load_model(copy.id) is not None


def test_simscape_success_requires_requested_file(tmp_path: Path) -> None:
    source = tmp_path / "sample.mdl"
    source.write_text(
        'Model { Name "sample"\n Block { BlockType Solid Name "base_link" Shape "Box" Dimensions "[1 1 1]" }\n}',
        encoding="utf-8",
    )
    converter = SimscapeToURDFConverter()
    memory = converter.convert(source)
    assert memory.success and memory.urdf_string
    output = tmp_path / "nested" / "sample.urdf"
    good = converter.convert(source, output)
    assert good.success and output.read_text(encoding="utf-8") == good.urdf_string
    directory = tmp_path / "directory.urdf"
    directory.mkdir()
    bad = converter.convert(source, directory)
    assert bad.errors and not bad.success and not directory.is_file()
