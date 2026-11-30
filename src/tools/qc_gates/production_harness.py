"""Fresh-process production export harness and anti-mock QC ratchet (#16066)."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import time

logger = logging.getLogger(__name__)

DRIVER_V2_BUNDLE_REL_PATH = Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
DRIVER_V2_BUNDLE_SHA256 = (
    "eaf196ed10e4c8b14c92de3d9b22ae0391570e15b5485517f4b41580d8814159"
)
_CHUNK_BYTES = 65536
_TIMESTAMP_TOLERANCE_S = 2.0
_SKIPPED_PATTERN = re.compile(r"\bSKIPPED\b")
_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfallback\b", re.IGNORECASE),
    re.compile(r"\bfalling\s+back\b", re.IGNORECASE),
    re.compile(r"\bsilent[-_ ]fallback\b", re.IGNORECASE),
)
_QC_MARKERS = frozenset(
    {
        "visual",
        "visual_qc",
        "physics",
        "physics_qc",
        "exporter",
        "exporter_qc",
        "showcase",
        "showcase_qc",
        "qc",
    }
)
_MOCK_CALL_NAMES = frozenset(
    {"patch", "object", "Mock", "MagicMock", "NonCallableMock", "setattr"}
)
_REAL_MUJOCO_CALLS = frozenset(
    {
        "mj_step",
        "mj_forward",
        "mj_kinematics",
        "mj_resetData",
        "from_xml_string",
        "from_xml_path",
        "MjData",
    }
)


class ProductionHarnessError(RuntimeError):
    """Base error for Stage B3 production harness failures."""


class AssetVerificationError(ProductionHarnessError):
    """Raised when a pinned asset is missing or fails SHA-256 verification."""


class ExportExecutionError(ProductionHarnessError):
    """Raised when fresh-process production export fails verification."""


class AntiMockRatchetError(ProductionHarnessError):
    """Raised when QC-tagged tests mock MuJoCo without real execution."""


@dataclass(frozen=True)
class ProductionExportResult:
    """Verified outcome of a fresh-process production export."""

    command: tuple[str, ...]
    returncode: int
    mp4_paths: tuple[Path, ...]
    stdout: str
    stderr: str
    asset_sha256: str


@dataclass(frozen=True)
class MockOnlyQcViolation:
    """Single anti-mock ratchet violation in a QC-tagged test file."""

    path: Path
    reason: str


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def compute_sha256(asset_path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for an existing file."""
    if not asset_path.is_file():
        raise AssetVerificationError(f"Pinned asset missing: {asset_path}")
    digest = hashlib.sha256()
    with asset_path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_pinned_asset(
    asset_path: Path | None = None,
    *,
    repo_root: Path | None = None,
    expected_sha256: str = DRIVER_V2_BUNDLE_SHA256,
) -> str:
    """Verify SHA-256 checksum of the pinned driver_v2_bundle.npz asset."""
    root = repo_root or _default_repo_root()
    target = asset_path if asset_path is not None else root / DRIVER_V2_BUNDLE_REL_PATH
    actual = compute_sha256(target)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise AssetVerificationError(
            f"Pinned asset checksum mismatch for {target}: "
            f"expected {expected}, got {actual}"
        )
    logger.info("Verified pinned asset %s (sha256=%s)", target, actual)
    return actual


def _scan_text_for_markers(text: str, source_label: str) -> None:
    if _SKIPPED_PATTERN.search(text):
        raise ExportExecutionError(f"Export reported skipped run in {source_label}")
    for pattern in _FALLBACK_PATTERNS:
        if pattern.search(text):
            raise ExportExecutionError(
                f"Export reported silent fallback marker ({pattern.pattern}) "
                f"in {source_label}"
            )


def _scan_receipt_json(receipt_path: Path) -> None:
    if not receipt_path.is_file():
        raise ExportExecutionError(f"Expected receipt missing: {receipt_path}")
    raw = receipt_path.read_text(encoding="utf-8")
    _scan_text_for_markers(raw, f"receipt {receipt_path}")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExportExecutionError(
            f"Invalid JSON in receipt {receipt_path}: {exc}"
        ) from exc
    if isinstance(payload, dict) and (
        payload.get("skipped") is True
        or payload.get("skipped_reason")
        or payload.get("fallback_used") is True
    ):
        raise ExportExecutionError(
            f"Receipt {receipt_path} recorded skipped/fallback status"
        )


def _validate_mp4_outputs(
    out_dir: Path, start_s: float, end_s: float
) -> tuple[Path, ...]:
    mp4_paths = tuple(sorted(out_dir.rglob("*.mp4")))
    if not mp4_paths:
        raise ExportExecutionError(f"No MP4 output produced in {out_dir}")
    for mp4 in mp4_paths:
        stat = mp4.stat()
        if stat.st_size <= 0:
            raise ExportExecutionError(f"MP4 output is empty: {mp4}")
        if (
            stat.st_mtime < start_s - _TIMESTAMP_TOLERANCE_S
            or stat.st_mtime > end_s + _TIMESTAMP_TOLERANCE_S
        ):
            raise ExportExecutionError(f"MP4 output timestamp drift: {mp4}")
    return mp4_paths


def run_production_export(
    out_dir: Path,
    *,
    repo_root: Path | None = None,
    bundle_path: Path | None = None,
    expected_sha256: str = DRIVER_V2_BUNDLE_SHA256,
    extra_args: Sequence[str] = (),
    receipt_paths: Sequence[Path] = (),
    timeout_s: float = 300.0,
    python_executable: str | None = None,
) -> ProductionExportResult:
    """Run ``python -m src.tools.native_viewer_export`` in a fresh subprocess."""
    root = (repo_root or _default_repo_root()).resolve()
    bundle = (
        bundle_path if bundle_path is not None else root / DRIVER_V2_BUNDLE_REL_PATH
    )
    asset_sha256 = verify_pinned_asset(bundle, expected_sha256=expected_sha256)
    cmd = (
        python_executable or sys.executable,
        "-m",
        "src.tools.native_viewer_export",
        "--bundle",
        str(bundle),
        "--out-dir",
        str(out_dir),
        *extra_args,
    )
    start_s = time.time()
    completed = subprocess.run(
        cmd, cwd=root, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    end_s = time.time()
    if completed.returncode != 0:
        raise ExportExecutionError(
            f"native_viewer_export exited with code {completed.returncode}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    _scan_text_for_markers(completed.stdout, "stdout")
    _scan_text_for_markers(completed.stderr, "stderr")
    for receipt in receipt_paths:
        _scan_receipt_json(receipt)
    mp4_paths = _validate_mp4_outputs(out_dir, start_s, end_s)
    return ProductionExportResult(
        command=cmd,
        returncode=completed.returncode,
        mp4_paths=mp4_paths,
        stdout=completed.stdout,
        stderr=completed.stderr,
        asset_sha256=asset_sha256,
    )


def _node_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _node_dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _has_qc_marker(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parts = _node_dotted_name(node).split(".")
            if len(parts) >= 3 and parts[-3:-1] == ["pytest", "mark"]:
                if parts[-1] in _QC_MARKERS:
                    return True
    return False


def _references_mj_model_or_data(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            val = sub.value.lower()
        elif isinstance(sub, (ast.Name, ast.Attribute)):
            val = _node_dotted_name(sub).lower()
        else:
            continue
        if "mjmodel" in val or "mjdata" in val:
            return True
    return False


def _analyzes_mock_only_qc(tree: ast.Module) -> bool:
    mocks_mj = False
    has_real_mujoco = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        leaf = _node_dotted_name(node.func).rsplit(".", maxsplit=1)[-1]
        if leaf in _MOCK_CALL_NAMES and _references_mj_model_or_data(node):
            mocks_mj = True
        if leaf in _REAL_MUJOCO_CALLS:
            has_real_mujoco = True
    return mocks_mj and not has_real_mujoco


def _iter_test_files(roots: Path | Sequence[Path]) -> list[Path]:
    root_list = [roots] if isinstance(roots, Path) else list(roots)
    files: list[Path] = []
    for root in root_list:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("test_*.py")))
            files.extend(sorted(root.rglob("*_test.py")))
    return sorted(set(files))


def scan_tests_for_mock_only_qc(
    roots: Path | Sequence[Path], *, raise_on_violation: bool = False
) -> list[MockOnlyQcViolation]:
    """Scan QC-tagged test files for mjModel/mjData mocks lacking real MuJoCo."""
    violations: list[MockOnlyQcViolation] = []
    for path in _iter_test_files(roots):
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            violations.append(
                MockOnlyQcViolation(path=path, reason=f"SyntaxError: {exc}")
            )
            continue
        if _has_qc_marker(tree) and _analyzes_mock_only_qc(tree):
            violations.append(
                MockOnlyQcViolation(
                    path=path,
                    reason="QC-tagged test mocks mjModel/mjData without real MuJoCo execution",
                )
            )
    if raise_on_violation and violations:
        summary = "; ".join(f"{v.path}: {v.reason}" for v in violations)
        raise AntiMockRatchetError(
            f"Anti-mock QC ratchet failed ({len(violations)} violation(s)): {summary}"
        )
    return violations
