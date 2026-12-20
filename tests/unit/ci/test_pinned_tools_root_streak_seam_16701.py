"""Offline zero-mock TDD suite for UpstreamDrift#16701 seam."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import pinned_tools_root_streak_seam_16701 as seam

pytestmark = pytest.mark.unit

SEAM_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "ci"
    / "pinned_tools_root_streak_seam_16701.py"
)
DIRS = ("shared", "sidekick", "chat", "python/src/utils")
FILES = ("contracts.py",)
WF = ".github/workflows/heavy-tests-opt-in.yml"


def _cfg() -> dict[str, object]:
    return {"required_dirs": DIRS, "required_files": FILES}


def _populate(root: Path) -> None:
    src = root / "vendor" / "ud-tools" / "src"
    for rel in DIRS:
        (src / rel).mkdir(parents=True, exist_ok=True)
        (src / rel / "__init__.py").write_text("", encoding="utf-8")
    (src / "contracts.py").write_text("CONTRACT_VERSION = 1\n", encoding="utf-8")


def _run(
    run_id: int, conclusion: str | None, when: str, **kw: Any
) -> dict[str, object]:
    rec: dict[str, object] = {
        "run_id": run_id,
        "workflow_file": kw.get("workflow_file", WF),
        "event": kw.get("event", "schedule"),
        "status": kw.get("status", "completed"),
        "conclusion": conclusion,
        "created_at_utc": when,
    }
    return rec


def _resolve(root: Path, **kw: Any) -> Any:
    args: dict[str, Any] = {
        "artifact_rel_root": "vendor/ud-tools/src",
        "version": "editable",
        "build_env": {},
        "build_config": _cfg(),
    }
    args.update(kw)
    return seam.resolve_pinned_tools_roots(project_root=root, **args)


def test_oct18_missing_roots_under_ci_editable_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "vendor" / "ud-tools").mkdir(parents=True)
    with pytest.raises(
        seam.PinnedToolsRootMissingError,
        match="Pinned Tools package roots are required",
    ):
        _resolve(tmp_path, build_env={"CI": "true"})


def test_populated_roots_pass_with_posix_mapping(tmp_path: Path) -> None:
    _populate(tmp_path)
    res = _resolve(tmp_path, version="3.0.0rc1", build_env={"CI": "true"})
    assert res.strict_required is True and res.missing_rel_paths == ()
    assert res.canonical_src_posix == "vendor/ud-tools/src"
    assert all(
        "\\" not in v and ".." not in v.split("/") for v in res.force_include.values()
    )
    assert "contracts.py" in ",".join(res.force_include.values())


def test_local_editable_empty_env_tolerates_missing_vendor(tmp_path: Path) -> None:
    res = _resolve(tmp_path)
    assert res.strict_required is False and "contracts.py" in res.missing_rel_paths


def test_two_scheduled_failures_alert_once_deduplicated() -> None:
    runs = [
        _run(21, "failure", "2026-10-25T02:20:07Z"),
        _run(20, "cancelled", "2026-10-22T02:20:07Z"),
        _run(19, None, "2026-10-21T02:20:07Z", status="in_progress"),
        _run(18, "failure", "2026-10-18T02:20:07Z"),
        _run(10, "success", "2026-10-11T02:20:07Z"),
    ]
    single = seam.evaluate_scheduled_streak_gate(
        runs[-2:], threshold=2, seen_incident_keys=frozenset()
    )
    assert single.streak == 1 and single.should_alert is False
    alert = seam.evaluate_scheduled_streak_gate(
        runs, threshold=2, seen_incident_keys=frozenset()
    )
    assert alert.streak == 2 and alert.failing_run_ids == (21, 18)
    assert alert.should_alert is True and len(alert.dedup_key) == 64
    seen = seam.evaluate_scheduled_streak_gate(
        runs, threshold=2, seen_incident_keys=frozenset({alert.dedup_key})
    )
    assert seen.streak == 2 and seen.should_alert is False


def test_gate_recomputes_verdict_from_forged_record() -> None:
    runs = [
        _run(20, "failure", "2026-10-25T02:20:07Z"),
        _run(19, "failure", "2026-10-18T02:20:07Z"),
    ]
    alerted = seam.evaluate_scheduled_streak_gate(
        runs, threshold=2, seen_incident_keys=frozenset()
    )
    assert alerted.should_alert is True
    runs[0] = _run(20, "success", "2026-10-25T02:20:07Z")
    again = seam.evaluate_scheduled_streak_gate(
        runs, threshold=2, seen_incident_keys=frozenset()
    )
    assert (
        again.streak == 0
        and again.should_alert is False
        and again.dedup_key != alerted.dedup_key
    )


def test_dbc_root_resolver_guards(tmp_path: Path) -> None:
    cases: list[tuple[Any, ...]] = [
        (
            tmp_path / "missing_proj",
            {},
            {},
            _cfg(),
            "vendor/ud-tools/src",
            FileNotFoundError,
        ),
        (
            tmp_path,
            {"version": "   ", "build_env": {"CI": "true"}},
            {},
            _cfg(),
            "vendor/ud-tools/src",
            seam.SeamContractError,
        ),
        (
            tmp_path,
            {"build_env": {"CI": "   "}},
            {},
            _cfg(),
            "vendor/ud-tools/src",
            seam.SeamContractError,
        ),
        (tmp_path, {"build_env": None}, {}, _cfg(), "vendor/ud-tools/src", TypeError),
        (tmp_path, {}, {}, ["wrong_cfg"], "vendor/ud-tools/src", TypeError),
        (tmp_path, {}, {}, _cfg(), "../outside/ud-tools", seam.SeamContractError),
        (tmp_path, {}, {}, _cfg(), "vendor\\ud-tools\\src", seam.SeamContractError),
        (
            tmp_path,
            {},
            {},
            _cfg(),
            "package-standalone-sidekick",
            seam.SeamContractError,
        ),
    ]
    for root, kw, _env, cfg, rel_root, exc in cases:
        with pytest.raises(exc):
            _resolve(root, artifact_rel_root=rel_root, build_config=cfg, **kw)


@pytest.mark.parametrize("bad_int", [True, False, 2.0, "2", None, 0, -1])
def test_dbc_rejects_bool_and_non_int_streak_inputs(bad_int: Any) -> None:
    valid = _run(10, "failure", "2026-10-18T02:20:07Z")
    with pytest.raises((TypeError, seam.SeamContractError)):
        seam.evaluate_scheduled_streak_gate(
            [valid], threshold=bad_int, seen_incident_keys=frozenset()
        )
    with pytest.raises((TypeError, seam.SeamContractError)):
        seam.evaluate_scheduled_streak_gate(
            [valid], threshold=2, prior_streak=bad_int if bad_int != 0 else True
        )


def test_dbc_rejects_held_workflow_and_ast_is_python_o_pure() -> None:
    held = _run(
        1,
        "failure",
        "2026-10-18T02:20:07Z",
        workflow_file=".github/workflows/package-standalone-sidekick.yml",
    )
    with pytest.raises(seam.SeamContractError, match="PATH_TRAVERSAL_OR_HELD_SURFACE"):
        seam.evaluate_scheduled_streak_gate(
            [held], threshold=2, seen_incident_keys=frozenset()
        )
    tree = ast.parse(SEAM_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"
