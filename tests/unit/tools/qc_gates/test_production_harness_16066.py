"""Unit tests for Stage B3 PR 1 production harness and anti-mock ratchet (#16066)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import textwrap

import pytest

from src.tools.qc_gates.production_harness import (
    DRIVER_V2_BUNDLE_REL_PATH,
    DRIVER_V2_BUNDLE_SHA256,
    AntiMockRatchetError,
    AssetVerificationError,
    ExportExecutionError,
    compute_sha256,
    run_production_export,
    scan_tests_for_mock_only_qc,
    verify_pinned_asset,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_pinned_driver_v2_bundle_matches_committed_sha256() -> None:
    """Committed driver_v2_bundle.npz matches the pinned SHA-256 digest."""
    bundle = Path(__file__).resolve().parents[4] / DRIVER_V2_BUNDLE_REL_PATH
    assert bundle.is_file() and verify_pinned_asset(bundle) == DRIVER_V2_BUNDLE_SHA256
    assert compute_sha256(bundle) == DRIVER_V2_BUNDLE_SHA256


def test_verify_pinned_asset_fails_closed(tmp_path: Path) -> None:
    """Missing or tampered pinned asset raises AssetVerificationError."""
    with pytest.raises(AssetVerificationError, match="missing"):
        verify_pinned_asset(tmp_path / "missing_bundle.npz")
    tampered = tmp_path / "driver_v2_bundle.npz"
    tampered.write_bytes(b"corrupted-payload")
    with pytest.raises(AssetVerificationError, match="mismatch"):
        verify_pinned_asset(tampered)


def _write_fake_exporter_repo(
    tmp_path: Path, script_body: str
) -> tuple[Path, Path, str]:
    repo = tmp_path / "repo"
    bundle = repo / DRIVER_V2_BUNDLE_REL_PATH
    bundle.parent.mkdir(parents=True, exist_ok=True)
    payload = b"deterministic-bundle-bytes"
    bundle.write_bytes(payload)
    pkg = repo / "src" / "tools" / "native_viewer_export"
    pkg.mkdir(parents=True, exist_ok=True)
    for init in (
        repo / "src" / "__init__.py",
        repo / "src" / "tools" / "__init__.py",
        pkg / "__init__.py",
    ):
        init.write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(textwrap.dedent(script_body), encoding="utf-8")
    return repo, bundle, hashlib.sha256(payload).hexdigest()


_HDR = (
    "import argparse, os, pathlib, sys, time\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--bundle', required=True); p.add_argument('--out-dir', required=True)\n"
    "out = pathlib.Path(p.parse_args().out_dir); out.mkdir(parents=True, exist_ok=True)\n"
)


def test_run_production_export_succeeds_with_fresh_nonempty_mp4(tmp_path: Path) -> None:
    """Fresh subprocess export producing non-empty MP4 and clean logs succeeds."""
    repo, bundle, digest = _write_fake_exporter_repo(
        tmp_path,
        _HDR + "(out / 'swing_mujoco.mp4').write_bytes(b'ftypmp42')\n"
        "sys.stdout.write('mujoco: 10 frames -> swing_mujoco.mp4\\n')\n",
    )
    res = run_production_export(
        tmp_path / "out",
        repo_root=repo,
        bundle_path=bundle,
        expected_sha256=digest,
        python_executable=sys.executable,
    )
    assert (
        res.returncode == 0
        and res.asset_sha256 == digest
        and [p.name for p in res.mp4_paths] == ["swing_mujoco.mp4"]
    )


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            "import sys; sys.stderr.write('boom\\n'); sys.exit(2)\n",
            "exited with code 2",
        ),
        (
            _HDR
            + "(out / 's.mp4').write_bytes(b'mp4')\nsys.stdout.write('SKIPPED\\n')\n",
            "skipped",
        ),
        (
            _HDR
            + "(out / 's.mp4').write_bytes(b'mp4')\nsys.stdout.write('fallback\\n')\n",
            "fallback",
        ),
        (_HDR + "(out / 'empty.mp4').write_bytes(b'')\n", "empty"),
        (
            _HDR
            + "m = out / 's.mp4'; m.write_bytes(b'x'); t = time.time() - 120; os.utime(m, (t, t))\n",
            "timestamp drift",
        ),
    ],
)
def test_run_production_export_fail_closed_cases(
    tmp_path: Path, body: str, match: str
) -> None:
    """Non-zero exit, skipped run, fallback marker, empty MP4, and drift fail closed."""
    repo, bundle, digest = _write_fake_exporter_repo(tmp_path, body)
    with pytest.raises(ExportExecutionError, match=match):
        run_production_export(
            tmp_path / "out", repo_root=repo, bundle_path=bundle, expected_sha256=digest
        )


def test_run_production_export_fails_on_receipt_fallback(tmp_path: Path) -> None:
    """Receipt JSON recording fallback_used=True fails closed."""
    repo, bundle, digest = _write_fake_exporter_repo(
        tmp_path, _HDR + "(out / 's.mp4').write_bytes(b'mp4')\n"
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"fallback_used": True}), encoding="utf-8")
    with pytest.raises(ExportExecutionError, match="fallback"):
        run_production_export(
            tmp_path / "out",
            repo_root=repo,
            bundle_path=bundle,
            expected_sha256=digest,
            receipt_paths=[receipt],
        )


def test_anti_mock_ratchet_rejects_mock_only_qc_and_allows_real_mujoco(
    tmp_path: Path,
) -> None:
    """Anti-mock ratchet rejects QC tests mocking mjModel/mjData without real MuJoCo."""
    bad = tmp_path / "test_bad_visual_qc.py"
    bad.write_text(
        "from unittest.mock import MagicMock, patch\nimport pytest\npytestmark = [pytest.mark.visual]\n"
        "def test_fake() -> None:\n    with patch('mujoco.MjModel'): MagicMock(spec='mjData')\n",
        encoding="utf-8",
    )
    (tmp_path / "test_good_physics_qc.py").write_text(
        "import mujoco, pytest\npytestmark = [pytest.mark.physics]\n"
        "def test_real() -> None:\n    m = mujoco.MjModel.from_xml_string('<mujoco/>'); mujoco.mj_step(m, mujoco.MjData(m))\n",
        encoding="utf-8",
    )
    (tmp_path / "test_untagged_unit.py").write_text(
        "from unittest.mock import MagicMock\nimport pytest\npytestmark = [pytest.mark.unit]\n"
        "def test_u() -> None: MagicMock(spec='mjModel')\n",
        encoding="utf-8",
    )
    assert [v.path for v in scan_tests_for_mock_only_qc(tmp_path)] == [bad]
    with pytest.raises(AntiMockRatchetError, match="test_bad_visual_qc.py"):
        scan_tests_for_mock_only_qc(tmp_path, raise_on_violation=True)
