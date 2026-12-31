"""Failing-first P0 vectors for UpstreamDrift#16898 Slice A (spec 3010)."""

from __future__ import annotations

import ast
from base64 import urlsafe_b64encode
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.shared.python.release import v3_rc_relocation_provenance as mod

pytestmark = pytest.mark.unit


def _must(cond: bool, detail: str) -> None:
    if not cond:
        pytest.fail(detail)


def _pep376_digest(payload: bytes) -> str:
    b64 = (
        urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
    )
    return f"sha256={b64}"


def test_zero_bare_asserts_and_python_o_bool_int_guard() -> None:
    for target in (mod, sys.modules[__name__]):
        tree = ast.parse(inspect.getsource(target))
        lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        _must(lines == [], f"Bare assert forbidden in {target.__name__}: lines {lines}")
    for bad in (True, False, 0, -5, 1.5, "8"):
        with pytest.raises(ValueError):
            mod._require_non_bool_int("max_binary_bytes", bad)
    repo_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            "import src.shared.python.release.v3_rc_relocation_provenance as m\n"
            "try:\n"
            "    m._require_non_bool_int('cap', True)\n"
            "except ValueError:\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n",
        ],
        check=False,
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root)},
    )
    _must(proc.returncode == 0, "Contract check stripped or bypassed under python -O")


@pytest.mark.parametrize(
    "bad_rel",
    [
        "models/ok.xml\x00.txt",
        "models/model.xml:hidden_ads",
        "python/mujoco.dll.",
        "python/mujoco.dll ",
        "models/CON.xml",
        "models/nul",
        "models/com1.bin",
        "models/lpt9.dat",
    ],
)
def test_p0_3_rejects_nul_ads_trailing_dot_space_and_reserved_names(
    tmp_path: Path, bad_rel: str
) -> None:
    with pytest.raises(ValueError):
        mod._resolve_inside_bundle(tmp_path, bad_rel)


def test_p0_3_forbids_symlinks_on_root_and_nested_entries(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    bundle = tmp_path / "bundle"
    outside.mkdir()
    bundle.mkdir()
    (outside / "secret.txt").write_text("/home/dev/.git/config", encoding="utf-8")
    link_dir = bundle / "linked_dir"
    try:
        os.symlink(outside, link_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink privilege unavailable on host: {exc}")
    with pytest.raises(ValueError, match="SYMLINK_FORBIDDEN"):
        mod.verify_zero_dev_path_leakage(bundle)


def test_p0_2_streaming_hash_cap_untracked_dll_dup_record_format_and_case_drift(
    tmp_path: Path,
) -> None:
    big = tmp_path / "oversized.dll"
    big.write_bytes(b"MZ" + b"\x00" * 2048)
    with pytest.raises(ValueError, match="BINARY_SIZE_EXCEEDED"):
        mod._pep376_sha256_file(big, max_binary_bytes=1024)

    b1 = tmp_path / "b_untracked"
    (b1 / "python" / "DLLs").mkdir(parents=True)
    (b1 / "python" / "Lib" / "site-packages" / "p-1.0.dist-info").mkdir(parents=True)
    (b1 / "python" / "DLLs" / "_ctypes.pyd").write_bytes(b"MZ\x90\x00pyd")
    (b1 / "python" / "Lib" / "site-packages" / "p-1.0.dist-info" / "RECORD").write_text(
        "", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        mod.verify_native_binary_provenance(b1)

    payload = b"MZ\x90\x00mujoco"
    good_hash = _pep376_digest(payload)
    for idx, rec_text in enumerate(
        [
            f"mujoco.dll,{good_hash},10\nmujoco.dll,{good_hash},10\n",
            "mujoco.dll,sha256=short,10\n",
            f"mujoco.dll,{good_hash},10\n",
        ]
    ):
        bn = tmp_path / f"b_rec_{idx}"
        sp = bn / "python" / "Lib" / "site-packages"
        di = sp / "mujoco-3.2.0.dist-info"
        di.mkdir(parents=True)
        disk_name = "MuJoCo.dll" if idx == 2 else "mujoco.dll"
        (sp / disk_name).write_bytes(payload)
        (di / "RECORD").write_text(rec_text, encoding="utf-8")
        with pytest.raises(ValueError):
            mod.verify_native_binary_provenance(bn)


@pytest.mark.parametrize(
    "yaml_body",
    [
        "models:\n  - id: m1\n    provider: null\n",
        "models:\n  - id: m1\n    source_root: ''\n",
        "models:\n  - id: m1\n    id: m1_dup\n    provider: upstream\n",
        "models:\n  - id: m1\n    provider: upstream\n    mass: .nan\n",
        "models:\n  - id: m1\n    provider: upstream\n    tol: .inf\n",
        "a: " * 1500 + "1\n",
    ],
)
def test_p0_1_rejects_null_blank_provenance_dup_keys_nonfinite_and_deep_yaml(
    tmp_path: Path, yaml_body: str
) -> None:
    cfg = tmp_path / "src" / "config"
    cfg.mkdir(parents=True)
    (cfg / "models.yaml").write_text(yaml_body, encoding="utf-8")
    with pytest.raises(ValueError):
        mod.verify_bundled_model_assets(tmp_path)


def test_p0_1_rejects_case_varied_c3_hold_and_oversized_yaml(tmp_path: Path) -> None:
    nested = tmp_path / "assets" / "nested"
    nested.mkdir(parents=True)
    (nested / "Driver-Head-460cc.xml").write_text("<mujoco/>", encoding="utf-8")
    cfg = tmp_path / "src" / "config"
    cfg.mkdir(parents=True)
    manifest = cfg / "models.yaml"
    manifest.write_text(
        "models:\n  - id: ok\n    provider: upstream\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="HELD_C3_ASSET_FORBIDDEN"):
        mod.verify_bundled_model_assets(tmp_path)

    (nested / "Driver-Head-460cc.xml").unlink()
    manifest.write_text("#" * 2_000_000 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MANIFEST_TOO_LARGE"):
        mod.verify_bundled_model_assets(tmp_path)


def test_pth_entry_with_embedded_nul_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "site-packages").mkdir()
    (tmp_path / "site-packages" / "bad.pth").write_text(
        "sub\x00dir\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="DEV_PATH_LEAK"):
        mod.verify_zero_dev_path_leakage(tmp_path)
