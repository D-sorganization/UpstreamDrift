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
_SKIPPED_RE = re.compile(r"\bSKIPPED\b")
_FALLBACK_RES = (
    re.compile(r"\bfallback\b", re.IGNORECASE),
    re.compile(r"\bfalling\s+back\b", re.IGNORECASE),
    re.compile(r"\bsilent[-_ ]fallback\b", re.IGNORECASE),
)
# Registered in pyproject.toml (--strict-markers)
_QC_MARKERS = frozenset({"gate", "validates_physics", "live_simulation", "e2e"})
_MOCK_CALLS = frozenset(
    {"patch", "object", "Mock", "MagicMock", "NonCallableMock", "setattr"}
)
_REAL_MJ = frozenset(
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
    """Single anti-mock ratchet violation in a QC-tagged test function."""

    path: Path
    reason: str


def compute_sha256(asset_path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for an existing file."""
    if not asset_path.is_file():
        raise AssetVerificationError(f"Pinned asset missing: {asset_path}")
    digest = hashlib.sha256()
    with asset_path.open("rb") as f:
        while chunk := f.read(65536):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_pinned_asset(
    asset_path: Path | None = None,
    *,
    repo_root: Path | None = None,
    expected_sha256: str = DRIVER_V2_BUNDLE_SHA256,
) -> str:
    """Verify SHA-256 checksum of the pinned driver_v2_bundle.npz asset."""
    root = repo_root or Path(__file__).resolve().parents[3]
    target = asset_path if asset_path is not None else root / DRIVER_V2_BUNDLE_REL_PATH
    actual = compute_sha256(target)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise AssetVerificationError(
            f"Pinned asset checksum mismatch for {target}: expected {expected}, got {actual}"
        )
    logger.info("Verified pinned asset %s (sha256=%s)", target, actual)
    return actual


def _scan_markers(text: str, label: str, engines: Sequence[str] = ()) -> None:
    for pat in _FALLBACK_RES:
        if pat.search(text):
            raise ExportExecutionError(
                f"Export reported silent fallback ({pat.pattern}) in {label}"
            )
    if not _SKIPPED_RE.search(text):
        return
    if not engines:
        raise ExportExecutionError(f"Export reported skipped run in {label}")
    sel = {e.lower() for e in engines}
    for line in text.splitlines():
        if _SKIPPED_RE.search(line):
            tag, sep, _ = line.partition(":")
            if not sep or tag.strip().lower() in sel:
                raise ExportExecutionError(f"Export reported skipped run in {label}")


def _scan_receipt(path: Path) -> None:
    if not path.is_file():
        raise ExportExecutionError(f"Expected receipt missing: {path}")
    raw = path.read_text(encoding="utf-8")
    _scan_markers(raw, f"receipt {path}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExportExecutionError(f"Invalid JSON in receipt {path}: {exc}") from exc
    if isinstance(data, dict) and (
        data.get("skipped") is True
        or data.get("skipped_reason")
        or data.get("fallback_used") is True
    ):
        raise ExportExecutionError(f"Receipt {path} recorded skipped/fallback status")


def _validate_mp4s(
    out_dir: Path, t0: float, t1: float, engines: Sequence[str], clips: Sequence[str]
) -> tuple[Path, ...]:
    mp4s = tuple(sorted(out_dir.rglob("*.mp4")))
    if not mp4s:
        raise ExportExecutionError(f"No MP4 output produced in {out_dir}")
    for mp4 in mp4s:
        st = mp4.stat()
        if st.st_size <= 0:
            raise ExportExecutionError(f"MP4 output is empty: {mp4}")
        with mp4.open("rb") as f:
            hdr = f.read(12)
        if len(hdr) < 12 or hdr[4:8] != b"ftyp":
            raise ExportExecutionError(f"MP4 output lacks ISO BMFF ftyp header: {mp4}")
        if st.st_mtime < t0 - 2.0 or st.st_mtime > t1 + 2.0:
            raise ExportExecutionError(f"MP4 output timestamp drift: {mp4}")
    names = {p.name for p in mp4s}
    if clips and (miss := [c for c in clips if c not in names]):
        raise ExportExecutionError(f"Missing expected MP4 clip(s): {miss}")
    if (
        not clips
        and engines
        and (
            miss_e := [
                e for e in engines if not any(e.lower() in n.lower() for n in names)
            ]
        )
    ):
        raise ExportExecutionError(f"Missing MP4 output for engine(s): {miss_e}")
    return mp4s


@dataclass(frozen=True)
class ExportOptions:
    """Optional configuration for ``run_production_export``."""

    swing: str = "driver"
    engines: Sequence[str] = ("mujoco",)
    expected_clip_names: Sequence[str] = ()
    extra_args: Sequence[str] = ()
    receipt_paths: Sequence[Path] = ()
    timeout_s: float = 300.0
    python_executable: str | None = None


def run_production_export(
    out_dir: Path,
    *,
    repo_root: Path | None = None,
    bundle_path: Path | None = None,
    expected_sha256: str = DRIVER_V2_BUNDLE_SHA256,
    options: ExportOptions | None = None,
) -> ProductionExportResult:
    """Run ``python -m src.tools.native_viewer_export`` in a fresh subprocess."""
    opts = options or ExportOptions()
    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    bundle = (
        bundle_path if bundle_path is not None else root / DRIVER_V2_BUNDLE_REL_PATH
    )
    sha = verify_pinned_asset(bundle, expected_sha256=expected_sha256)
    eng = ("--engines", ",".join(opts.engines)) if opts.engines else ()
    cmd = (
        opts.python_executable or sys.executable,
        "-m",
        "src.tools.native_viewer_export",
        "--bundle",
        str(bundle),
        "--out",
        str(out_dir),
        "--swing",
        opts.swing,
        *eng,
        *opts.extra_args,
    )
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=opts.timeout_s,
        check=False,
    )
    t1 = time.time()
    if proc.returncode != 0:
        raise ExportExecutionError(
            f"native_viewer_export exited with code {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    _scan_markers(proc.stdout, "stdout", opts.engines)
    _scan_markers(proc.stderr, "stderr", opts.engines)
    for r in opts.receipt_paths:
        _scan_receipt(r)
    return ProductionExportResult(
        cmd,
        proc.returncode,
        _validate_mp4s(out_dir, t0, t1, opts.engines, opts.expected_clip_names),
        proc.stdout,
        proc.stderr,
        sha,
    )


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p = _dotted(node.value)
        return f"{p}.{node.attr}" if p else node.attr
    return ""


def _has_qc(node: ast.AST, pt_ns: set[str], mk_ns: set[str]) -> bool:
    for s in ast.walk(node):
        if isinstance(s, ast.Attribute) and s.attr in _QC_MARKERS:
            parts = _dotted(s).split(".")
            if (len(parts) >= 3 and parts[-3] in pt_ns and parts[-2] == "mark") or (
                len(parts) >= 2 and parts[-2] in mk_ns
            ):
                return True
    return False


def _fn_is_mock_only_qc(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, mj_ns: set[str], mj_fns: set[str]
) -> bool:
    mock_vars: set[str] = set()
    mocks_mj = False
    has_real = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Subscript)
                    and _dotted(t.value).endswith("sys.modules")
                    and isinstance(t.slice, ast.Constant)
                    and t.slice.value == "mujoco"
                ):
                    mocks_mj = True
            if (
                isinstance(node.value, ast.Call)
                and _dotted(node.value.func).rsplit(".", 1)[-1] in _MOCK_CALLS
            ):
                mock_vars.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.With):
            for it in node.items:
                if (
                    isinstance(it.context_expr, ast.Call)
                    and _dotted(it.context_expr.func).rsplit(".", 1)[-1] in _MOCK_CALLS
                    and isinstance(it.optional_vars, ast.Name)
                ):
                    mock_vars.add(it.optional_vars.id)
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        parts = _dotted(node.func).split(".")
        leaf = parts[-1]
        if (
            leaf == "setitem"
            and len(node.args) >= 2
            and _dotted(node.args[0]).endswith("sys.modules")
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "mujoco"
        ):
            mocks_mj = True
        if leaf in _MOCK_CALLS:
            for s in ast.walk(node):
                val = (
                    s.value.lower()
                    if isinstance(s, ast.Constant) and isinstance(s.value, str)
                    else _dotted(s).lower()
                )
                if "mjmodel" in val or "mjdata" in val or "mujoco" in val:
                    mocks_mj = True
        if leaf in _REAL_MJ and (
            (len(parts) == 1 and leaf in mj_fns and leaf not in mock_vars)
            or (len(parts) >= 2 and parts[0] in mj_ns and parts[0] not in mock_vars)
        ):
            has_real = True
    return mocks_mj and not has_real


def scan_tests_for_mock_only_qc(
    roots: Path | Sequence[Path], *, raise_on_violation: bool = False
) -> list[MockOnlyQcViolation]:
    """Scan QC-tagged test functions for mjModel/mjData/mujoco mocks lacking real MuJoCo."""
    rlist = [roots] if isinstance(roots, Path) else list(roots)
    files: set[Path] = set()
    for r in rlist:
        if r.is_file():
            files.add(r)
        elif r.is_dir():
            files.update(r.rglob("test_*.py"))
            files.update(r.rglob("*_test.py"))
    violations: list[MockOnlyQcViolation] = []
    for path in sorted(files):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            violations.append(MockOnlyQcViolation(path, f"SyntaxError: {exc}"))
            continue
        pt_ns: set[str] = set()
        mk_ns: set[str] = set()
        mj_ns: set[str] = set()
        mj_fns: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    (
                        pt_ns
                        if a.name == "pytest"
                        else mj_ns
                        if a.name == "mujoco"
                        else set()
                    ).add(a.asname or a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom) and n.module:
                for a in n.names:
                    loc = a.asname or a.name
                    if n.module == "pytest" and a.name == "mark":
                        mk_ns.add(loc)
                    elif n.module == "mujoco" and a.name in _REAL_MJ:
                        mj_fns.add(loc)
        mod_qc = any(
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)
            and _has_qc(n.value, pt_ns, mk_ns)
            for n in tree.body
        )
        for n in tree.body:
            if isinstance(
                n, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and n.name.startswith("test"):
                if (
                    mod_qc or any(_has_qc(d, pt_ns, mk_ns) for d in n.decorator_list)
                ) and _fn_is_mock_only_qc(n, mj_ns, mj_fns):
                    violations.append(
                        MockOnlyQcViolation(
                            path,
                            f"{n.name}: QC test mocks MuJoCo without real MuJoCo execution",
                        )
                    )
    if raise_on_violation and violations:
        raise AntiMockRatchetError(
            f"Anti-mock QC ratchet failed ({len(violations)}): "
            + "; ".join(f"{v.path}: {v.reason}" for v in violations)
        )
    return violations
