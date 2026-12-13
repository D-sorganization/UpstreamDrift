"""Keep standard gravity literals out of owned source (issues #13791, #16606)."""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
GRAVITY_LITERAL = re.compile(r"(?<![\w.])(?:-?9\.81|9\.8)(?![\w.])")
MJCF_GRAVITY = re.compile(r'\bgravity\s*=\s*["\'][^"\']*(?:-?9\.81|9\.8)(?![\w.])')
#: Any declared gravity vector: MJCF attribute, SDF element or Gazebo extension.
GRAVITY_DECLARATION = re.compile(
    r"""
    \bgravity\s*=\s*["'](?P<attribute>[^"']+)["']
    | <gravity>\s*(?P<element>[^<]+?)\s*</gravity>
    """,
    re.VERBOSE,
)
#: The one canonical magnitude; MJCF/URDF/SDF declarations must match it.
STANDARD_GRAVITY_M_S2 = 9.80665
MODEL_SUFFIXES = {".xml", ".urdf", ".sdf"}

# These files intentionally retain values that cannot be converted in this
# slice. Every entry names the reason, and the test rejects stale entries.
ALLOWLIST: dict[str, str] = {
    "src/engines/physics_engines/mujoco/myo_sim/arm/myoarm_simple.xml": (
        "Vendored MyoSuite model asset; preserve upstream source unchanged."
    ),
    "src/engines/physics_engines/mujoco/myo_sim/body/myobody.xml": (
        "Vendored MyoSuite model asset; preserve upstream source unchanged."
    ),
    "src/engines/physics_engines/mujoco/myo_sim/body/myoupperbody.xml": (
        "Vendored MyoSuite model asset; preserve upstream source unchanged."
    ),
    "src/tools/shot_pattern_analysis/academic_plots.py": (
        "9.8 is the plot height in inches, not a gravity value."
    ),
    "src/shared/python/putting_dynamics/counter_torque.py": (
        "Ports the putting studio's closed-form couple model, which uses g = 9.81;"
        " its studio parity test pins every column to 1e-12 (#14469)."
    ),
    "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/Scripts/Dataset Generator/golf_swing_dataset_20251030/trial_002_20251030_192719.csv": (
        "Recorded capture data; values are observations, not source constants."
    ),
}

#: ``STANDARD_GRAVITY*`` names may only alias the canonical constant, never
#: repeat its numeric literal. The pinned Tools child copy is edited upstream.
STANDARD_GRAVITY_ALLOWLIST: dict[str, str] = {
    "src/shared/python/sidekick/utils/unit_constants.py": (
        "Pinned Tools child copy; the canonical value is owned by the Tools repository."
    ),
}


def _source_files(suffixes: set[str]) -> list[Path]:
    return sorted(
        path
        for path in (REPO_ROOT / "src").rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _gravity_literal_files() -> set[str]:
    matches: set[str] = set()
    for path in _source_files({".py", ".xml", ".urdf", ".sdf", ".m", ".csv"}):
        source = _read(path)
        if source is None:
            continue
        suffix = path.suffix.lower()
        if suffix == ".py":
            if not GRAVITY_LITERAL.search(source):
                continue
            tree = ast.parse(source, filename=str(path))
            has_literal = any(
                isinstance(node, ast.Constant)
                and isinstance(node.value, float)
                and node.value in {9.8, 9.81}
                for node in ast.walk(tree)
            )
        elif suffix in MODEL_SUFFIXES:
            has_literal = bool(MJCF_GRAVITY.search(source))
        else:
            has_literal = bool(GRAVITY_LITERAL.search(source))
        if has_literal:
            matches.add(path.relative_to(REPO_ROOT).as_posix())
    return matches


def _is_numeric_literal(node: ast.expr | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _standard_gravity_literal_files() -> set[str]:
    """Files assigning a ``STANDARD_GRAVITY*`` name from a numeric literal."""
    matches: set[str] = set()
    for path in _source_files({".py"}):
        source = _read(path)
        if source is None or "STANDARD_GRAVITY" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            if not _is_numeric_literal(value):
                continue
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if any(name.startswith("STANDARD_GRAVITY") for name in names):
                matches.add(path.relative_to(REPO_ROOT).as_posix())
                break
    return matches


def _is_standard_gravity_vector(text: str) -> bool:
    try:
        components = [float(part) for part in re.split(r"[\s,]+", text.strip()) if part]
    except ValueError:
        return False
    return bool(components) and math.isclose(
        math.hypot(*components), STANDARD_GRAVITY_M_S2, rel_tol=1e-12
    )


def _model_gravity_deviations() -> dict[str, list[str]]:
    """Declared MJCF/URDF/SDF gravity vectors that are not standard gravity."""
    deviations: dict[str, list[str]] = {}
    for path in _source_files(MODEL_SUFFIXES):
        source = _read(path)
        if source is None:
            continue
        for match in GRAVITY_DECLARATION.finditer(source):
            declaration = match.group("attribute") or match.group("element")
            if not _is_standard_gravity_vector(declaration):
                deviations.setdefault(
                    path.relative_to(REPO_ROOT).as_posix(), []
                ).append(declaration.strip())
    return deviations


def test_owned_source_uses_canonical_gravity_constant() -> None:
    matches = _gravity_literal_files()
    stale_allowlist = set(ALLOWLIST) - matches
    unallowlisted = matches - set(ALLOWLIST)

    assert not unallowlisted, (
        "Replace standard-gravity literals with GRAVITY_M_S2 or add a reasoned, "
        f"scoped follow-up allowlist entry: {sorted(unallowlisted)}"
    )
    assert not stale_allowlist, (
        f"Stale gravity literal allowlist entries: {sorted(stale_allowlist)}"
    )


def test_standard_gravity_names_alias_the_canonical_constant() -> None:
    matches = _standard_gravity_literal_files()

    assert not matches - set(STANDARD_GRAVITY_ALLOWLIST), (
        "Assign STANDARD_GRAVITY* from the canonical GRAVITY_M_S2/STANDARD_GRAVITY "
        f"constant, not a literal: {sorted(matches - set(STANDARD_GRAVITY_ALLOWLIST))}"
    )
    assert not set(STANDARD_GRAVITY_ALLOWLIST) - matches, (
        "Stale STANDARD_GRAVITY allowlist entries: "
        f"{sorted(set(STANDARD_GRAVITY_ALLOWLIST) - matches)}"
    )


def test_model_gravity_declarations_use_canonical_gravity() -> None:
    deviations = _model_gravity_deviations()
    unallowlisted = set(deviations) - set(ALLOWLIST)

    assert not unallowlisted, (
        "MJCF/URDF/SDF gravity must be the standard-gravity vector "
        f"(0 0 -{STANDARD_GRAVITY_M_S2}): "
        f"{ {path: deviations[path] for path in sorted(unallowlisted)} }"
    )


def test_gravity_allowlist_entries_have_reasons() -> None:
    assert all(reason.strip() for reason in ALLOWLIST.values())
    assert all(reason.strip() for reason in STANDARD_GRAVITY_ALLOWLIST.values())


def test_ud_31_tuple_literal_detected() -> None:
    """UD-31: AST lint guard catches 9.81 in tuple literals and negative forms."""
    source = "gravity = (0.0, 0.0, -9.81)"
    tree = ast.parse(source)
    has_literal = any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, float)
        and node.value in {9.8, 9.81}
        for node in ast.walk(tree)
    )
    assert has_literal
