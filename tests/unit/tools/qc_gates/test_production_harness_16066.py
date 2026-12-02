"""Unit tests for Stage B3 PR 1 production harness and anti-mock ratchet (#16066)."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import textwrap
import types

import pytest

from src.tools.qc_gates.production_harness import (
    DRIVER_V2_BUNDLE_REL_PATH,
    DRIVER_V2_BUNDLE_SHA256,
    AntiMockRatchetError,
    AssetVerificationError,
    ExportExecutionError,
    ExportOptions,
    compute_sha256,
    run_production_export,
    scan_tests_for_mock_only_qc,
    verify_pinned_asset,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
_REPO = Path(__file__).resolve().parents[4]
_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"
_HDR = (
    "import argparse, os, pathlib, sys, time\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--bundle', required=True); p.add_argument('--out', required=True)\n"
    "p.add_argument('--swing', required=True); p.add_argument('--engines', default='mujoco')\n"
    "out = pathlib.Path(p.parse_args().out); out.mkdir(parents=True, exist_ok=True)\n"
)


def _fake_repo(tmp_path: Path, body: str) -> tuple[Path, Path, str]:
    repo = tmp_path / "repo"
    bundle = repo / DRIVER_V2_BUNDLE_REL_PATH
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_bytes(b"deterministic-bundle-bytes")
    pkg = repo / "src" / "tools" / "native_viewer_export"
    pkg.mkdir(parents=True, exist_ok=True)
    for p in (
        repo / "src" / "__init__.py",
        repo / "src" / "tools" / "__init__.py",
        pkg / "__init__.py",
    ):
        p.write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(textwrap.dedent(body), encoding="utf-8")
    return repo, bundle, hashlib.sha256(b"deterministic-bundle-bytes").hexdigest()


def test_pinned_driver_v2_bundle_matches_committed_sha256() -> None:
    """Committed driver_v2_bundle.npz matches the pinned SHA-256 digest."""
    bundle = _REPO / DRIVER_V2_BUNDLE_REL_PATH
    assert bundle.is_file() and verify_pinned_asset(bundle) == DRIVER_V2_BUNDLE_SHA256
    assert compute_sha256(bundle) == DRIVER_V2_BUNDLE_SHA256


def test_verify_pinned_asset_fails_closed(tmp_path: Path) -> None:
    """Missing or tampered pinned asset raises AssetVerificationError."""
    with pytest.raises(AssetVerificationError, match="missing"):
        verify_pinned_asset(tmp_path / "missing_bundle.npz")
    bad = tmp_path / "driver_v2_bundle.npz"
    bad.write_bytes(b"corrupted-payload")
    with pytest.raises(AssetVerificationError, match="mismatch"):
        verify_pinned_asset(bad)


def test_run_production_export_matches_exporter_cli_and_optional_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generated argv parses with native_viewer_export.cli.build_parser and allows optional skips."""
    repo, bundle, digest = _fake_repo(
        tmp_path,
        _HDR + f"(out / 'driver_mujoco.mp4').write_bytes({_MP4!r})\n"
        "sys.stdout.write('mujoco: 10 frames -> driver_mujoco.mp4\\npinocchio: SKIPPED\\n')\n",
    )
    res = run_production_export(
        tmp_path / "out",
        repo_root=repo,
        bundle_path=bundle,
        expected_sha256=digest,
        options=ExportOptions(
            engines=("mujoco",),
            expected_clip_names=("driver_mujoco.mp4",),
            python_executable=sys.executable,
        ),
    )
    if importlib.util.find_spec("pyproj") is None:
        stub = types.ModuleType("pyproj")
        stub.CRS = stub.Transformer = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pyproj", stub)
    parsed = (
        importlib.import_module("src.tools.native_viewer_export.cli")
        .build_parser()
        .parse_args(list(res.command[3:]))
    )
    assert (
        parsed.bundle == bundle
        and parsed.out == tmp_path / "out"
        and parsed.swing == "driver"
    )
    assert res.returncode == 0 and [p.name for p in res.mp4_paths] == [
        "driver_mujoco.mp4"
    ]


def test_run_production_export_fail_closed_cases(tmp_path: Path) -> None:
    """Non-zero exit, selected-engine skip, fallback, corrupt/missing MP4, and drift fail closed."""
    cases = [
        (
            "import sys; sys.stderr.write('boom\\n'); sys.exit(2)\n",
            "exited with code 2",
        ),
        (
            _HDR
            + f"(out / 'driver_mujoco.mp4').write_bytes({_MP4!r})\nsys.stdout.write('mujoco: SKIPPED\\n')\n",
            "skipped",
        ),
        (
            _HDR
            + f"(out / 'driver_mujoco.mp4').write_bytes({_MP4!r})\nsys.stdout.write('fallback\\n')\n",
            "fallback",
        ),
        (_HDR + "(out / 'driver_mujoco.mp4').write_bytes(b'')\n", "empty"),
        (_HDR + "(out / 'driver_mujoco.mp4').write_bytes(b'x')\n", "ftyp"),
        (
            _HDR + f"(out / 'unrelated.mp4').write_bytes({_MP4!r})\n",
            "Missing MP4 output",
        ),
        (
            _HDR
            + f"m = out / 'driver_mujoco.mp4'; m.write_bytes({_MP4!r}); t = time.time() - 120; os.utime(m, (t, t))\n",
            "timestamp drift",
        ),
    ]
    for i, (body, match) in enumerate(cases):
        case_dir = tmp_path / f"case_{i}"
        repo, bundle, digest = _fake_repo(case_dir, body)
        with pytest.raises(ExportExecutionError, match=match):
            run_production_export(
                case_dir / "out",
                repo_root=repo,
                bundle_path=bundle,
                expected_sha256=digest,
            )


def test_run_production_export_fails_on_receipt_fallback(tmp_path: Path) -> None:
    """Receipt JSON recording fallback_used=True fails closed."""
    repo, bundle, digest = _fake_repo(
        tmp_path, _HDR + f"(out / 'driver_mujoco.mp4').write_bytes({_MP4!r})\n"
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"fallback_used": True}), encoding="utf-8")
    with pytest.raises(ExportExecutionError, match="fallback"):
        run_production_export(
            tmp_path / "out",
            repo_root=repo,
            bundle_path=bundle,
            expected_sha256=digest,
            options=ExportOptions(receipt_paths=[receipt]),
        )


def test_anti_mock_ratchet_catches_all_bypass_shapes(tmp_path: Path) -> None:
    """Anti-mock ratchet rejects mock-ctx, MagicMock.mj_step, aliased mark, sys.modules, and sibling mocks."""
    cases = [
        (
            "test_patch_ctx.py",
            "from unittest.mock import patch\nimport pytest\npytestmark=[pytest.mark.gate]\ndef test_a():\n    with patch('mujoco.from_xml_string') as m: m.from_xml_string('<mujoco/>')\n",
        ),
        (
            "test_magic.py",
            "from unittest.mock import MagicMock, patch\nimport pytest\npytestmark=[pytest.mark.validates_physics]\ndef test_b():\n    fake=MagicMock(); patch('mujoco.MjData', fake); fake.mj_step(fake.MjModel, fake.MjData)\n",
        ),
        (
            "test_alias_mark.py",
            "from pytest import mark\nfrom unittest.mock import MagicMock\n@mark.gate\ndef test_c(): MagicMock(spec='mjModel')\n",
        ),
        (
            "test_sys_modules.py",
            "import sys, types, pytest\n@pytest.mark.e2e\ndef test_d(): sys.modules['mujoco'] = types.ModuleType('mujoco')\n",
        ),
        (
            "test_sibling.py",
            "import mujoco, pytest\nfrom unittest.mock import MagicMock\npytestmark=[pytest.mark.gate]\ndef test_ok(): m=mujoco.MjModel.from_xml_string('<mujoco/>'); mujoco.mj_step(m, mujoco.MjData(m))\ndef test_bad(): MagicMock(spec='mjData')\n",
        ),
    ]
    for i, (name, src) in enumerate(cases):
        case_dir = tmp_path / f"bypass_{i}"
        case_dir.mkdir()
        bad = case_dir / name
        bad.write_text(src, encoding="utf-8")
        assert [v.path for v in scan_tests_for_mock_only_qc(case_dir)] == [bad]
        with pytest.raises(AntiMockRatchetError, match=name):
            scan_tests_for_mock_only_qc(case_dir, raise_on_violation=True)


def test_anti_mock_ratchet_allows_real_mujoco_and_enforces_repo_tests(
    tmp_path: Path,
) -> None:
    """Real MuJoCo QC test passes, untagged unit mock passes, and repo tests pass the wired gate."""
    (tmp_path / "test_good.py").write_text(
        "import mujoco, pytest\npytestmark=[pytest.mark.validates_physics]\n"
        "def test_real(): m=mujoco.MjModel.from_xml_string('<mujoco/>'); mujoco.mj_step(m, mujoco.MjData(m))\n",
        encoding="utf-8",
    )
    (tmp_path / "test_unit.py").write_text(
        "from unittest.mock import MagicMock\nimport pytest\npytestmark=[pytest.mark.unit]\ndef test_u(): MagicMock(spec='mjModel')\n",
        encoding="utf-8",
    )
    assert scan_tests_for_mock_only_qc(tmp_path, raise_on_violation=True) == []
    assert scan_tests_for_mock_only_qc(_REPO / "tests", raise_on_violation=True) == []
