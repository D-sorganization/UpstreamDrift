"""Unit-conversion round-trip parity for OpenSim motion tables (#16346).

OpenSim stores rotational coordinates in degrees when a table header says
``inDegrees=yes``; UpstreamDrift works in radians. Every reader must agree on
that header, convert rotations only, and refuse a header it cannot interpret:
a degree table read as radians is wrong by a factor of 57.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.musculoskeletal_swing import write_sto
from src.engines.physics_engines.opensim.python.spine import (
    golf_input,
    inverse_dynamics,
)
from src.engines.physics_engines.opensim.python.tour_matching import document_ik

pytestmark = pytest.mark.unit

ANGLE = "lumbar_rotation"
SLIDE = "pelvis_tx"
TIMES = np.linspace(0.0, 0.3, 4)
ANGLE_RAD = np.array([-np.pi, -0.25, 0.0, 1.5])
SLIDE_M = np.array([-0.5, 0.0, 0.25, 1.0])


class _FileTable:
    """The slice of ``TimeSeriesTable`` the readers use, parsed from a real file."""

    def __init__(self, path: str) -> None:
        header, body = Path(path).read_text(encoding="utf-8").split("endheader\n")
        self._meta = dict(
            line.split("=", 1) for line in header.splitlines() if "=" in line
        )
        rows = body.splitlines()
        self._labels = rows[0].split("\t")[1:]
        self._data = np.array([[float(x) for x in r.split("\t")] for r in rows[1:]])

    def hasTableMetaDataKey(self, key: str) -> bool:
        return key in self._meta

    def getTableMetaDataAsString(self, key: str) -> str:
        return self._meta[key]

    def getTableMetaDataKeys(self) -> list[str]:
        return list(self._meta)

    def getNumRows(self) -> int:
        return len(self._data)

    def getColumnLabels(self) -> list[str]:
        return self._labels

    def getIndependentColumn(self) -> np.ndarray:
        return self._data[:, 0]

    def getDependentColumnAtIndex(self, index: int) -> np.ndarray:
        return self._data[:, index + 1]

    def getDependentColumn(self, name: str) -> np.ndarray:
        return self.getDependentColumnAtIndex(self._labels.index(name))

    def getRowAtIndex(self, row: int) -> np.ndarray:
        return self._data[row, 1:]


Reader = Callable[[Path], tuple[np.ndarray, np.ndarray]]


def _read_document_ik(path: Path) -> tuple[np.ndarray, np.ndarray]:
    _, q = document_ik._load_mot_table(path, [ANGLE, SLIDE], [True, False])
    return q[:, 0], q[:, 1]


def _read_golf_input(path: Path) -> tuple[np.ndarray, np.ndarray]:
    _, values, in_degrees, _ = golf_input._read_table(path, {ANGLE, SLIDE})
    # This reader reports the flag; its callers scale the rotational columns.
    angle = np.radians(values[ANGLE]) if in_degrees else values[ANGLE]
    return angle, values[SLIDE]


def _read_inverse_dynamics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    _, cols = inverse_dynamics._read_mot(object(), path)
    return cols[ANGLE], cols[SLIDE]


@pytest.fixture(params=[_read_document_ik, _read_golf_input, _read_inverse_dynamics])
def reader(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Reader:
    runtime = SimpleNamespace(TimeSeriesTable=_FileTable)
    for module in (document_ik, golf_input, inverse_dynamics):
        monkeypatch.setattr(module, "import_opensim", lambda: runtime)
    monkeypatch.setattr(
        inverse_dynamics, "_coordinate_names", lambda _model: [ANGLE, SLIDE]
    )
    monkeypatch.setattr(
        inverse_dynamics, "_is_rotational", lambda _model, name: name == ANGLE
    )
    return request.param


def _write(path: Path, *, in_degrees: bool, header: str | None = None) -> Path:
    angle = np.degrees(ANGLE_RAD) if in_degrees else ANGLE_RAD
    write_sto(path, TIMES, {ANGLE: angle, SLIDE: SLIDE_M}, in_degrees=in_degrees)
    if header is not None:
        flag = f"inDegrees={'yes' if in_degrees else 'no'}\n"
        text = path.read_text(encoding="utf-8")
        assert flag in text
        path.write_text(text.replace(flag, header), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("in_degrees", "header"),
    [
        (True, None),
        (False, None),
        (True, "inDegrees=Yes\n"),
        (True, "inDegrees= YES \n"),
        (False, "inDegrees=No\n"),
    ],
)
def test_motion_table_round_trips_to_si(
    reader: Reader, tmp_path: Path, in_degrees: bool, header: str | None
) -> None:
    path = _write(tmp_path / "m.sto", in_degrees=in_degrees, header=header)
    angle, slide = reader(path)
    # write_sto keeps nine significant digits.
    np.testing.assert_allclose(angle, ANGLE_RAD, rtol=1e-8, atol=0.0)
    np.testing.assert_array_equal(slide, SLIDE_M)


@pytest.mark.parametrize("flag", ["", "true", "1", "degrees"])
def test_uninterpretable_unit_header_fails_closed(
    reader: Reader, tmp_path: Path, flag: str
) -> None:
    path = _write(tmp_path / "m.sto", in_degrees=True, header=f"inDegrees={flag}\n")
    with pytest.raises(ValueError, match="inDegrees"):
        reader(path)


def test_missing_unit_header_keeps_each_reader_policy(
    reader: Reader, tmp_path: Path
) -> None:
    """Spine readers document radians as the default; document IK requires the key."""
    path = _write(tmp_path / "m.sto", in_degrees=False, header="")
    if reader is _read_document_ik:
        with pytest.raises(ValueError, match="inDegrees"):
            reader(path)
        return
    angle, _ = reader(path)
    np.testing.assert_allclose(angle, ANGLE_RAD, rtol=1e-8, atol=0.0)
