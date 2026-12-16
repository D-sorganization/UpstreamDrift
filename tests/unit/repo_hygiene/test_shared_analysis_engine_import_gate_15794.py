"""#15794 B4: import-lint gate for direct engine imports in shared analysis.

Shared analysis, reporting and playback must reach engines through the
``SimulationOutput`` record and the optional ``DynamicsQuery`` seam, never by
importing an engine package. The gate is a ratchet: existing violations are
grandfathered by exact (path, module) pair with a reason, new ones fail, and a
grandfathered pair that no longer occurs must be removed from the baseline.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.check_shared_analysis_engine_imports import (
    DEFAULT_CONFIG_PATH,
    EngineImportGateConfig,
    EngineImportViolation,
    check_engine_imports,
    load_gate_config,
    main,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _config_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "gated_roots": ["pkg/analysis", "pkg/reporting"],
        "forbidden_top_level_modules": ["mujoco", "pydrake", "pinocchio"],
        "forbidden_module_prefixes": ["src.engines"],
        "grandfathered": [],
    }
    base.update(overrides)
    return base


def _write(root: Path, relative: str, text: str) -> Path:
    for gated in _config_dict()["gated_roots"]:
        (root / gated).mkdir(parents=True, exist_ok=True)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _config(raw: dict[str, Any]) -> EngineImportGateConfig:
    return EngineImportGateConfig.from_mapping(raw)


def test_live_repository_passes_the_gate() -> None:
    """The committed baseline matches the tree: no new and no stale pairs."""
    config = load_gate_config(REPO_ROOT / DEFAULT_CONFIG_PATH)
    result = check_engine_imports(REPO_ROOT, config)
    assert result.violations == ()
    assert result.stale_grandfathered == ()
    assert result.files_scanned > 0


def test_live_gate_covers_analysis_reporting_and_playback() -> None:
    config = load_gate_config(REPO_ROOT / DEFAULT_CONFIG_PATH)
    for root in (
        "src/shared/python/analysis",
        "src/shared/python/reporting",
        "src/shared/python/playback",
    ):
        assert root in config.gated_roots
    for engine in ("mujoco", "pydrake", "pinocchio", "opensim", "myosuite"):
        assert engine in config.forbidden_top_level_modules
    assert "src.engines" in config.forbidden_module_prefixes


@pytest.mark.parametrize(
    ("source", "module"),
    [
        ("import mujoco\n", "mujoco"),
        ("import pydrake.all as pd\n", "pydrake.all"),
        ("from pinocchio import rnea\n", "pinocchio"),
        ("from src.engines.physics_engines import x\n", "src.engines.physics_engines"),
        ("def f():\n    import mujoco  # lazy\n    return mujoco\n", "mujoco"),
        ("from src import engines\n", "src.engines"),
        ("from src.engines import physics_engines as pe\n", "src.engines"),
    ],
    ids=[
        "import",
        "dotted",
        "from",
        "engines-prefix",
        "lazy",
        "from-parent",
        "from-alias",
    ],
)
def test_a_new_direct_engine_import_is_a_violation(
    tmp_path: Path, source: str, module: str
) -> None:
    _write(tmp_path, "pkg/analysis/new_feature.py", source)
    result = check_engine_imports(tmp_path, _config(_config_dict()))
    assert result.violations == (
        EngineImportViolation(
            "pkg/analysis/new_feature.py", module, 1 + ("def" in source)
        ),
    )


def test_allowed_imports_and_ungated_roots_pass(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pkg/analysis/ok.py",
        "import numpy\nfrom src.shared.python.biomechanics import simulation_output\n"
        "from . import sibling\nimport mujoco_tools_like_name\nfrom src.engineson import y\n",
    )
    _write(tmp_path, "pkg/engines_glue/adapter.py", "import mujoco\n")
    result = check_engine_imports(tmp_path, _config(_config_dict()))
    assert result.violations == ()
    assert result.files_scanned == 1


def test_grandfathered_pair_is_allowed_but_only_that_pair(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/reporting/legacy.py", "import mujoco\nimport pydrake\n")
    raw = _config_dict(
        grandfathered=[
            {
                "path": "pkg/reporting/legacy.py",
                "module": "mujoco",
                "reason": "pre-gate MuJoCo-only report (#15794 B6)",
            }
        ]
    )
    result = check_engine_imports(tmp_path, _config(raw))
    assert result.violations == (
        EngineImportViolation("pkg/reporting/legacy.py", "pydrake", 2),
    )
    assert result.stale_grandfathered == ()


def test_a_grandfathered_pair_that_no_longer_occurs_is_stale(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/analysis/migrated.py", "import numpy\n")
    raw = _config_dict(
        grandfathered=[
            {"path": "pkg/analysis/migrated.py", "module": "mujoco", "reason": "old"}
        ]
    )
    result = check_engine_imports(tmp_path, _config(raw))
    assert result.violations == ()
    assert result.stale_grandfathered == (("pkg/analysis/migrated.py", "mujoco"),)
    assert not result.ok


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.pop("gated_roots"), "gated_roots"),
        (lambda d: d.update(gated_roots=[]), "gated_roots"),
        (lambda d: d.update(gated_roots=["/abs/path"]), "relative"),
        (lambda d: d.update(forbidden_top_level_modules="mujoco"), "forbidden_top"),
        (lambda d: d.update(forbidden_module_prefixes=[""]), "forbidden_module"),
        (
            lambda d: d.update(grandfathered=[{"path": "a.py", "module": "mujoco"}]),
            "reason",
        ),
        (
            lambda d: d.update(
                grandfathered=[
                    {"path": "a.py", "module": "mujoco", "reason": "r"},
                    {"path": "a.py", "module": "mujoco", "reason": "r"},
                ]
            ),
            "duplicate",
        ),
    ],
    ids=[
        "missing-roots",
        "empty-roots",
        "absolute-root",
        "string-not-list",
        "empty-prefix",
        "no-reason",
        "duplicate-pair",
    ],
)
def test_malformed_config_is_refused(mutate: Any, match: str) -> None:
    raw = copy.deepcopy(_config_dict())
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        EngineImportGateConfig.from_mapping(raw)


def test_missing_gated_root_and_bad_repo_root_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="gated root"):
        check_engine_imports(tmp_path, _config(_config_dict()))
    with pytest.raises(ValueError, match="repo_root"):
        check_engine_imports(tmp_path / "nope", _config(_config_dict()))


def test_cli_exit_codes(tmp_path: Path) -> None:
    assert main(["--repo-root", str(REPO_ROOT)]) == 0
    _write(tmp_path, "pkg/analysis/x.py", "import mujoco\n")
    _write(tmp_path, "pkg/reporting/y.py", "")
    config_path = _write(tmp_path, "gate.json", json.dumps(_config_dict()))
    assert main(["--repo-root", str(tmp_path), "--config", str(config_path)]) == 1


def test_from_parent_import_flags_only_the_forbidden_name(tmp_path: Path) -> None:
    """``from src import shared, engines`` reports ``src.engines`` and nothing else."""
    _write(tmp_path, "pkg/analysis/parent.py", "from src import shared, engines\n")
    result = check_engine_imports(tmp_path, _config(_config_dict()))
    assert result.violations == (
        EngineImportViolation("pkg/analysis/parent.py", "src.engines", 1),
    )
