"""Package legal-content gate: held dataset payloads must not ship.

The wheel and sdist are distribution artifacts, so content that is held
pending license disposition (the Pinocchio club-swing ``.mat`` payloads and
MATLAB Drive tags) must never enter them. Those payloads moved to the
private ``UD_Capture_Data_Private`` repository under #16532; they remain in
git history but are no longer tracked on ``main``.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = ROOT / "scripts" / "legal" / "check_package_legal_content.py"

_spec = importlib.util.spec_from_file_location("check_package_legal_content", _SCRIPT)
assert _spec is not None
assert _spec.loader is not None
_gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _gate
_spec.loader.exec_module(_gate)

archive_members = _gate.archive_members
find_package_violations = _gate.find_package_violations
main = _gate.main

_HELD_MAT = "src/engines/physics_engines/pinocchio/data/club_swing_dataset/GW_ProV1.mat"
_HELD_TAG = (
    "src/engines/physics_engines/pinocchio/data/club_swing_dataset/.MATLABDriveTag"
)


def _wheel(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "upstream_drift-2.1.3-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        for name in names:
            wheel.writestr(name, b"payload")
    return path


def _sdist(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "upstream_drift-2.1.3.tar.gz"
    with tarfile.open(path, "w:gz") as sdist:
        for name in names:
            data = b"payload"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            sdist.addfile(info, io.BytesIO(data))
    return path


def test_wheel_reads_members(tmp_path: Path) -> None:
    assert archive_members(_wheel(tmp_path, ["src/api/app.py"])) == ["src/api/app.py"]


def test_sdist_reads_members(tmp_path: Path) -> None:
    members = archive_members(_sdist(tmp_path, ["upstream_drift-2.1.3/src/api/app.py"]))
    assert members == ["upstream_drift-2.1.3/src/api/app.py"]


def test_held_mat_and_drive_tag_are_violations() -> None:
    assert find_package_violations([_HELD_MAT, _HELD_TAG]) == [_HELD_MAT, _HELD_TAG]


def test_clean_wheel_passes(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, ["src/api/app.py", "ui/dist/index.html"])
    assert main([str(wheel)]) == 0


def test_wheel_with_held_payload_fails(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, ["src/api/app.py", _HELD_MAT])
    assert main([str(wheel)]) == 1


def test_sdist_with_held_payload_fails(tmp_path: Path) -> None:
    # The sdist root directory differs, so the held prefix must match inside it.
    sdist_member = (
        "upstream_drift-2.1.3/src/engines/physics_engines/pinocchio/data/"
        "club_swing_dataset/GW_ProV1.mat"
    )
    assert main([str(_sdist(tmp_path, [sdist_member]))]) == 1


def test_missing_archive_is_a_usage_error(tmp_path: Path) -> None:
    assert main([str(tmp_path / "absent.whl")]) == 2


def test_pyproject_excludes_held_content_from_packages() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    excludes = config["tool"]["hatch"]["build"]["exclude"]

    assert (
        "src/engines/physics_engines/pinocchio/data/club_swing_dataset/**/*.mat"
        in excludes
    )
    assert (
        "src/engines/physics_engines/pinocchio/data/club_swing_dataset/**/.MATLABDriveTag"
        in excludes
    )
