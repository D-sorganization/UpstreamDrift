"""Failing-first TDD suite for UpstreamDrift#16382 extracted zip relocation & DLL provenance."""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import os
from pathlib import Path

import pytest

from src.shared.python.release.v3_rc_relocation_provenance import (
    BundleRelocationReport,
    RelocationProvenanceError,
    audit_extracted_rc_bundle,
    verify_bundled_model_assets,
    verify_launcher_relocatability,
    verify_native_binary_provenance,
    verify_zero_dev_path_leakage,
)

pytestmark = pytest.mark.unit


def _pep376_sha256(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _stage_minimal_rc_bundle(root: Path) -> Path:
    """Create a synthetic, relocatable extracted v3.0-rc bundle on disk (zero mocks)."""
    bundle = root / "Üpstrëam Drîft v3.0-rc 日本語"
    site_pkgs = bundle / "python" / "Lib" / "site-packages"
    mujoco_dir = site_pkgs / "mujoco"
    pyqt_dir = site_pkgs / "PyQt6" / "Qt6" / "bin"
    mj_dist = site_pkgs / "mujoco-3.2.0.dist-info"
    qt_dist = site_pkgs / "PyQt6-6.7.1.dist-info"
    assets_dir = bundle / "src" / "engines" / "physics_engines" / "mujoco" / "assets"
    cfg_dir = bundle / "src" / "config"
    for d in (mujoco_dir, pyqt_dir, mj_dist, qt_dist, assets_dir, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Root-relative launchers
    (bundle / "launch_upstream_drift.bat").write_text(
        '@echo off\r\n"%~dp0python\\python.exe" "%~dp0launch_upstream_drift.py" %*\r\n',
        encoding="utf-8",
    )
    (bundle / "launch_upstream_drift.py").write_text(
        "from pathlib import Path\nROOT = Path(__file__).resolve().parent\n",
        encoding="utf-8",
    )
    (site_pkgs / "upstream_drift_src.pth").write_text(
        "..\\..\\..\\src\n", encoding="utf-8"
    )

    # Native binaries + PEP 376 RECORD ledgers
    mj_dll = b"MZ\x90\x00MUJOCO_WIN64_DLL_PAYLOAD"
    mj_pyd = b"MZ\x90\x00MUJOCO_STRUCTS_PYD_PAYLOAD"
    qt_dll = b"MZ\x90\x00QT6CORE_WIN64_DLL_PAYLOAD"
    qt_pyd = b"MZ\x90\x00QT6WIDGETS_PYD_PAYLOAD"
    (mujoco_dir / "mujoco.dll").write_bytes(mj_dll)
    (mujoco_dir / "_structs.cp311-win_amd64.pyd").write_bytes(mj_pyd)
    (pyqt_dir / "Qt6Core.dll").write_bytes(qt_dll)
    (site_pkgs / "PyQt6" / "QtWidgets.pyd").write_bytes(qt_pyd)

    (mj_dist / "RECORD").write_text(
        f"mujoco/mujoco.dll,{_pep376_sha256(mj_dll)},{len(mj_dll)}\n"
        f"mujoco/_structs.cp311-win_amd64.pyd,{_pep376_sha256(mj_pyd)},{len(mj_pyd)}\n"
        "mujoco-3.2.0.dist-info/RECORD,,\n",
        encoding="utf-8",
    )
    (qt_dist / "RECORD").write_text(
        f"PyQt6/Qt6/bin/Qt6Core.dll,{_pep376_sha256(qt_dll)},{len(qt_dll)}\n"
        f"PyQt6/QtWidgets.pyd,{_pep376_sha256(qt_pyd)},{len(qt_pyd)}\n"
        "PyQt6-6.7.1.dist-info/RECORD,,\n",
        encoding="utf-8",
    )

    # Model registry + bundled XML asset (with held C3 model unbundled on disk)
    pendulum_xml = assets_dir / "double_pendulum.xml"
    pendulum_xml.write_text("<mujoco model='dp'/>\n", encoding="utf-8")
    (cfg_dir / "models.yaml").write_text(
        "models:\n"
        "  - id: double_pendulum\n"
        "    path: src/engines/physics_engines/mujoco/assets/double_pendulum.xml\n"
        "  - id: held_driver_c3\n"
        "    held: true\n"
        "    path: src/engines/physics_engines/mujoco/assets/driver-head-460cc.xml\n",
        encoding="utf-8",
    )
    return bundle


def test_clean_relocatable_bundle_passes_full_audit(tmp_path: Path) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    report = audit_extracted_rc_bundle(bundle)
    assert isinstance(report, BundleRelocationReport)
    assert report.verified_native_binaries == 4
    assert report.verified_model_assets == 1
    assert report.anchor_distributions == frozenset({"mujoco", "PyQt6"})


@pytest.mark.parametrize(
    ("rel_file", "leaked_content"),
    [
        (
            "launch_upstream_drift.bat",
            '@"C:\\Users\\buildbot\\venv\\Scripts\\python.exe" app.py\n',
        ),
        (
            "python/pyvenv.cfg",
            "home = D:\\a\\UpstreamDrift\\UpstreamDrift\\.venv\\Scripts\n",
        ),
        (
            "python/Lib/site-packages/mujoco-3.2.0.dist-info/direct_url.json",
            '{"url": "file:///C:/Users/dev/wheels/mujoco.whl"}',
        ),
        (
            "python/Lib/site-packages/editable_leak.pth",
            "/home/runner/work/UpstreamDrift/src\n",
        ),
        (
            "python/Lib/site-packages/forward_slash_leak.cfg",
            "home = D:/a/UpstreamDrift/UpstreamDrift/.venv/Scripts\n",
        ),
        (
            "python/Lib/site-packages/mujoco-3.2.0.dist-info/json_escaped.json",
            '{"home": "C:\\\\Users\\\\buildbot\\\\venv"}',
        ),
        (
            "launch_env_leak.bat",
            '@set "PYTHONHOME=%USERPROFILE%\\venv"\r\n',
        ),
    ],
)
def test_zero_dev_path_leakage_rejects_host_paths(
    tmp_path: Path, rel_file: str, leaked_content: str
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    target = bundle / Path(rel_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(leaked_content, encoding="utf-8")
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_zero_dev_path_leakage(bundle)
    assert exc_info.value.code == "DEV_PATH_LEAK"


def test_launcher_relocatability_rejects_missing_dp0_anchor(tmp_path: Path) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / "launch_upstream_drift.bat").write_text(
        "@echo off\r\npython.exe launch_upstream_drift.py\r\n", encoding="utf-8"
    )
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_launcher_relocatability(bundle)
    assert exc_info.value.code == "NON_RELOCATABLE_LAUNCHER"


def test_native_binary_provenance_detects_tampered_and_untracked_dll(
    tmp_path: Path,
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    site_pkgs = bundle / "python" / "Lib" / "site-packages"

    # Case 1: Untracked rogue DLL injected into PyQt6
    rogue = site_pkgs / "PyQt6" / "Qt6" / "bin" / "rogue_inject.dll"
    rogue.write_bytes(b"MZ_ROGUE")
    with pytest.raises(RelocationProvenanceError) as exc_untracked:
        verify_native_binary_provenance(bundle)
    assert exc_untracked.value.code == "UNTRACKED_NATIVE_BINARY"
    rogue.unlink()

    # Case 2: Single-byte tamper in mujoco.dll breaks PEP 376 RECORD digest
    mj_dll_path = site_pkgs / "mujoco" / "mujoco.dll"
    mj_dll_path.write_bytes(mj_dll_path.read_bytes() + b"\x00")
    with pytest.raises(RelocationProvenanceError) as exc_tamper:
        verify_native_binary_provenance(bundle)
    assert exc_tamper.value.code == "NATIVE_HASH_MISMATCH"


def test_model_asset_verifier_catches_missing_xml_and_held_c3_leak(
    tmp_path: Path,
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    assets_dir = bundle / "src" / "engines" / "physics_engines" / "mujoco" / "assets"

    # Held C3 file physically present on disk must fail closed
    c3_file = assets_dir / "driver-head-460cc.xml"
    c3_file.write_text("<mujoco/>", encoding="utf-8")
    with pytest.raises(RelocationProvenanceError) as exc_hold:
        verify_bundled_model_assets(bundle)
    assert exc_hold.value.code == "HELD_ASSET_PRESENT"
    c3_file.unlink()

    # Deleting required non-held asset must fail closed
    (assets_dir / "double_pendulum.xml").unlink()
    with pytest.raises(RelocationProvenanceError) as exc_missing:
        verify_bundled_model_assets(bundle)
    assert exc_missing.value.code == "MISSING_MODEL_ASSET"


def test_model_asset_verifier_passes_on_real_shipped_manifest(tmp_path: Path) -> None:
    """AC-04 against the shipped launcher registry, not only a synthetic fixture."""
    import yaml

    repo_root = Path(__file__).resolve().parents[3]
    real_yaml = repo_root / "src" / "config" / "models.yaml"
    data = yaml.safe_load(real_yaml.read_text(encoding="utf-8"))
    bundle = tmp_path / "bundle"
    cfg_dir = bundle / "src" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "models.yaml").write_text(
        real_yaml.read_text(encoding="utf-8"), encoding="utf-8"
    )
    staged = 0
    for item in data["models"]:
        if not isinstance(item, dict) or item.get("hidden") is True:
            continue
        if "provider" in item or "source_root" in item:
            continue
        raw = item.get("path")
        if not isinstance(raw, str) or "://" in raw:
            continue
        if Path(raw).suffix == "":
            continue
        source = repo_root / raw
        if not source.is_file() or source.name == "driver-head-460cc.xml":
            continue
        target = bundle / raw
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        staged += 1
    assert staged > 40
    assert verify_bundled_model_assets(bundle) == staged


def test_audit_rejects_bool_max_scan_bytes_pre_coercion(tmp_path: Path) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    with pytest.raises(RelocationProvenanceError) as exc_info:
        audit_extracted_rc_bundle(bundle, max_scan_bytes=True)
    assert exc_info.value.code == "INVALID_SCAN_BUDGET"


@pytest.mark.parametrize(
    ("rel_file", "payload", "encoding"),
    [
        ("launch_upstream_drift.bat", r"SET SRC=C:\repo\.git\config", "utf-16-le"),
        ("setup_cache.bat", r"SET SHARE=\\buildsrv\cache\wheelhouse", "utf-8"),
        ("ci_env.cfg", "export TMP_BUILD=/opt/ci_runner/work", "utf-8"),
        ("win_paths.cmd", "set CFG=C:\\Program Files\\Acme\\run", "utf-8"),
        ("user_env.ps1", "set X=%LOCALAPPDATA%\\Acme\\cache", "utf-8"),
    ],
)
def test_dev_path_leakage_catches_utf16_backslash_git_unc_and_host_roots(
    tmp_path: Path, rel_file: str, payload: str, encoding: str
) -> None:
    """Audit 3000 P1-1: BOM/NUL-aware decoding plus UNC, .git\\, /opt/, Program Files."""
    bundle = _stage_minimal_rc_bundle(tmp_path)
    target = bundle / rel_file
    if encoding == "utf-8":
        target.write_text(payload, encoding="utf-8")
    else:
        target.write_bytes(payload.encode(encoding))
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_zero_dev_path_leakage(bundle)
    assert exc_info.value.code == "DEV_PATH_LEAK"


def test_dev_path_leakage_fails_closed_on_undecodable_text(tmp_path: Path) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / "truncated_script.ps1").write_bytes(b"\xff\xfe\x41")
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_zero_dev_path_leakage(bundle)
    assert exc_info.value.code == "DEV_PATH_LEAK"


def test_launcher_relocatability_rejects_comment_spoofed_dp0(tmp_path: Path) -> None:
    """Audit 3000 P1-2: REM-commented %~dp0 must not anchor a hardcoded interpreter."""
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / "launch_upstream_drift.bat").write_text(
        "REM %~dp0\r\nC:\\Python312\\python.exe app.py\r\n", encoding="utf-8"
    )
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_launcher_relocatability(bundle)
    assert exc_info.value.code == "NON_RELOCATABLE_LAUNCHER"


def test_launcher_relocatability_rejects_commented_file_anchor_and_pythonhome(
    tmp_path: Path,
) -> None:
    """Audit 3000 P1-2: ``# __file__`` in a comment is not a live AST anchor."""
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / "launch_upstream_drift.py").write_text(
        "# __file__\nimport os\nos.environ['PYTHONHOME'] = '/opt/py'\n",
        encoding="utf-8",
    )
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_launcher_relocatability(bundle)
    assert exc_info.value.code == "NON_RELOCATABLE_LAUNCHER"


def test_launcher_relocatability_rejects_lowercase_pythonpath_and_abs_sys_path(
    tmp_path: Path,
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / "launch_upstream_drift.py").write_text(
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parent\n"
        "import sys\n"
        "sys.path.insert(0, '/opt/hardcoded/site-packages')\n"
        "os.environ['pythonpath'] = 'x'\n",
        encoding="utf-8",
    )
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_launcher_relocatability(bundle)
    assert exc_info.value.code == "NON_RELOCATABLE_LAUNCHER"


def test_record_rows_above_site_packages_are_out_of_scope(tmp_path: Path) -> None:
    """A real installer RECORD lists script entry points above site-packages.

    ``pip`` and ``setuptools`` record their ``Scripts/*.exe`` launchers relative
    to the dist-info directory (``../../Scripts/pip.exe``), which is outside the
    "native binaries under site-packages" contract this verifier enforces. Such a
    row must not reject a faithful bundle on its own; the script executable it
    names stays enforced through ``RELEASE_MANIFEST.json``.
    """
    bundle = _stage_minimal_rc_bundle(tmp_path)
    site_pkgs = bundle / "python" / "Lib" / "site-packages"
    scripts = bundle / "python" / "Scripts"
    scripts.mkdir()
    pip_exe = b"MZ\x90\x00PIP_LAUNCHER_EXE"
    (scripts / "pip.exe").write_bytes(pip_exe)
    pip_dist = site_pkgs / "pip-24.0.dist-info"
    pip_dist.mkdir()
    (pip_dist / "RECORD").write_text(
        f"../../Scripts/pip.exe,{_pep376_sha256(pip_exe)},{len(pip_exe)}\n",
        encoding="utf-8",
    )

    with pytest.raises(RelocationProvenanceError) as exc_manifest:
        verify_native_binary_provenance(bundle)
    assert exc_manifest.value.code == "UNTRACKED_NATIVE_BINARY"

    (bundle / "RELEASE_MANIFEST.json").write_text(
        json.dumps(
            {
                "native_binaries": [
                    {
                        "path": "python/Scripts/pip.exe",
                        "sha256_pep376": _pep376_sha256(pip_exe),
                        "size_bytes": len(pip_exe),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    count, anchors = verify_native_binary_provenance(bundle)
    assert count == 5
    assert anchors == frozenset({"mujoco", "PyQt6"})


def test_runtime_manifest_must_stay_inside_bundle(tmp_path: Path) -> None:
    """The runtime manifest is bundle-local: an escaping path is rejected, never read."""
    bundle = _stage_minimal_rc_bundle(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    manifest = outside / "RELEASE_MANIFEST.json"
    manifest.write_text(json.dumps({"native_binaries": []}), encoding="utf-8")
    scripts = bundle / "python" / "Scripts"
    scripts.mkdir()
    (scripts / "pip.exe").write_bytes(b"MZ\x90\x00PIP_LAUNCHER_EXE")
    for escaping in ("../outside/RELEASE_MANIFEST.json", str(manifest)):
        with pytest.raises(RelocationProvenanceError) as exc_info:
            verify_native_binary_provenance(bundle, runtime_manifest_rel=escaping)
        assert exc_info.value.code == "INVALID_RUNTIME_MANIFEST"


def test_default_required_anchors_are_mujoco_and_pyqt6() -> None:
    """The default anchor list is the one documentation must name: mujoco, PyQt6."""
    default = (
        inspect.signature(verify_native_binary_provenance)
        .parameters["required_anchors"]
        .default
    )
    assert default == ("mujoco", "PyQt6")


def test_pyqt6_qt6_distribution_is_attributed_to_the_pyqt6_anchor(
    tmp_path: Path,
) -> None:
    """``PyQt6_Qt6`` is covered by the ``PyQt6`` prefix anchor, not required itself."""
    bundle = _stage_minimal_rc_bundle(tmp_path)
    site_pkgs = bundle / "python" / "Lib" / "site-packages"
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_native_binary_provenance(
            bundle, required_anchors=("mujoco", "PyQt6_Qt6")
        )
    assert exc_info.value.code == "MISSING_NATIVE_BINARY"
    (site_pkgs / "PyQt6-6.7.1.dist-info").rename(
        site_pkgs / "PyQt6_Qt6-6.7.1.dist-info"
    )
    count, anchors = verify_native_binary_provenance(bundle)
    assert count == 4
    assert anchors == frozenset({"mujoco", "PyQt6"})


def test_out_of_scope_record_rows_skip_before_digest_validation(
    tmp_path: Path,
) -> None:
    """PEP 376 allows empty hash/size for installer-generated files.

    A row naming a path above ``site-packages`` is already out of this verifier's
    provenance contract, so its digest/size columns must not be parsed at all:
    rejecting ``../../Scripts/pip.exe,,`` fails a faithful bundle on a row the
    check discards anyway, while the script executable itself stays enforced from
    the disk side through ``RELEASE_MANIFEST.json``.
    """
    bundle = _stage_minimal_rc_bundle(tmp_path)
    site_pkgs = bundle / "python" / "Lib" / "site-packages"
    scripts = bundle / "python" / "Scripts"
    scripts.mkdir()
    pip_exe = b"MZ\x90\x00PIP_LAUNCHER_EXE"
    (scripts / "pip.exe").write_bytes(pip_exe)
    pip_dist = site_pkgs / "pip-24.0.dist-info"
    pip_dist.mkdir()
    (pip_dist / "RECORD").write_text(
        "../../Scripts/pip.exe,,\n"
        "../../Scripts/pip.exe\n"
        "../../Scripts/pip-script.py,sha256=short,12\n",
        encoding="utf-8",
    )
    (bundle / "RELEASE_MANIFEST.json").write_text(
        json.dumps(
            {
                "native_binaries": [
                    {
                        "path": "python/Scripts/pip.exe",
                        "sha256_pep376": _pep376_sha256(pip_exe),
                        "size_bytes": len(pip_exe),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    count, anchors = verify_native_binary_provenance(bundle)
    assert count == 5
    assert anchors == frozenset({"mujoco", "PyQt6"})


def _site_packages(bundle: Path) -> Path:
    return bundle / "python" / "Lib" / "site-packages"


@pytest.mark.parametrize(
    ("rel_file", "content"),
    [
        (
            "launch_upstream_drift.bat",
            '@echo off\nset PYTHONHOME=E:\\py\n"%~dp0python\\python.exe" x.py\n',
        ),
        ("python/PYVENV.CFG", "home = E:\\py\n"),
        ("python/Lib/site-packages/leak.PTH", "E:\\build\\src\n"),
        (
            "python/Lib/site-packages/leak.pth",
            "import sys; sys.path.insert(0, r'E:\\build\\src')\n",
        ),
        (
            "python/Lib/site-packages/leak.pth",
            "import\tsys; sys.path.append(r'E:\\build\\src')\n",
        ),
        ("python/Lib/site-packages/leak.pth", "import sys; sys.path.append(\n"),
        ("launch_upstream_drift.py", "x = __file__\ny = " + "-" * 100_000 + "1\n"),
    ],
    ids=[
        "bat-pythonhome",
        "cfg-case",
        "pth-case",
        "pth-import-insert",
        "pth-import-tab-append",
        "pth-import-unparsable",
        "py-parser-overflow",
    ],
)
def test_launcher_rejects_host_bound_startup_surfaces(
    tmp_path: Path, rel_file: str, content: str
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / rel_file).write_text(content, encoding="utf-8")
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_launcher_relocatability(bundle)
    assert exc_info.value.code == "NON_RELOCATABLE_LAUNCHER"


def test_pth_import_line_without_absolute_path_is_accepted(tmp_path: Path) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (_site_packages(bundle) / "distutils-precedence.pth").write_text(
        "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; os.environ.get(var, 'local')\n",
        encoding="utf-8",
    )
    verify_launcher_relocatability(bundle)


@pytest.mark.parametrize(
    "tail", [b"\xff\xfe.txt,,\n", b"a" * 200_000 + b",,\n"], ids=["utf8", "csv-field"]
)
def test_malformed_record_fails_closed_as_contract_error(
    tmp_path: Path, tail: bytes
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    record = _site_packages(bundle) / "mujoco-3.2.0.dist-info" / "RECORD"
    record.write_bytes(record.read_bytes() + tail)
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_native_binary_provenance(bundle)
    assert exc_info.value.code == "INVALID_RECORD"


def test_deeply_nested_runtime_manifest_fails_closed(tmp_path: Path) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    (bundle / "python" / "python.exe").write_bytes(b"MZ")
    (bundle / "RELEASE_MANIFEST.json").write_text("[" * 200_000, encoding="utf-8")
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_native_binary_provenance(bundle)
    assert exc_info.value.code == "INVALID_RUNTIME_MANIFEST"


@pytest.mark.parametrize("scalar", ["2026-13-45", "!!int abc"])
def test_unconstructible_yaml_scalar_fails_closed(tmp_path: Path, scalar: str) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    models_yaml = bundle / "src" / "config" / "models.yaml"
    with models_yaml.open("a", encoding="utf-8") as handle:
        handle.write(f"    released: {scalar}\n")
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_bundled_model_assets(bundle)
    assert exc_info.value.code == "INVALID_MANIFEST_YAML"


def test_unreadable_directory_is_not_silently_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _stage_minimal_rc_bundle(tmp_path)
    real_scandir = os.scandir

    def _deny_pyqt(path: str) -> object:
        if Path(path).name == "PyQt6":
            raise PermissionError(13, "denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _deny_pyqt)
    with pytest.raises(RelocationProvenanceError) as exc_info:
        verify_zero_dev_path_leakage(bundle)
    assert exc_info.value.code == "UNREADABLE_BUNDLE_ENTRY"
