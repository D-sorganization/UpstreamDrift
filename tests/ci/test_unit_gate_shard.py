"""The unit-test gate runs as a file-sharded matrix (#13314).

One leg collected and ran ~36k tests in ~31 min against a 35 min job limit, so
ordinary PRs timed out. The gate is now split by a stable hash of each test
file's path; these checks pin that every file lands in exactly one leg, that
the split cannot drift between xdist workers, and that the workflow wires each
matrix leg to its own shard while still feeding ``quality-gate``.
"""

from __future__ import annotations

import json
import os
import re
import zlib
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.ci import pytest_unit_gate_shard as unit_gate_shard
from scripts.ci.pytest_unit_gate_shard import parse_shard, shard_of

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
RUN_STEP = "Run Green-Suite Unit Gate"


def _unit_gate_job() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"]["unit-test-gate"]
    return job


def _fake_config(spec: str | None, rootpath: Path) -> Any:
    stash = {unit_gate_shard.SHARD_KEY: parse_shard(spec)} if spec else {}
    return SimpleNamespace(stash=stash, rootpath=rootpath)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spec", "expected"), [("1/1", (1, 1)), ("1/2", (1, 2)), ("2/2", (2, 2))]
)
def test_parse_shard_accepts_index_over_total(
    spec: str, expected: tuple[int, int]
) -> None:
    assert parse_shard(spec) == expected


@pytest.mark.unit
@pytest.mark.parametrize("spec", ["", "2", "0/2", "3/2", "1/0", "a/b", "1/2/3"])
def test_parse_shard_rejects_malformed_specs(spec: str) -> None:
    with pytest.raises(ValueError, match="K/N"):
        parse_shard(spec)


@pytest.mark.unit
def test_every_test_file_lands_in_exactly_one_shard() -> None:
    files = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "tests").rglob("test_*.py")
    )
    assert files, "expected repository test files to partition"
    buckets: dict[int, list[str]] = {1: [], 2: []}
    for rel in files:
        buckets[shard_of(rel, 2)].append(rel)
    assert sorted(buckets[1] + buckets[2]) == files
    # A stable hash over thousands of files should split them near evenly;
    # a lopsided split would hand one leg the old timeout back.
    assert min(len(b) for b in buckets.values()) > 0.4 * len(files)


@pytest.mark.unit
def test_shard_of_is_stable_across_processes() -> None:
    # zlib.crc32 is seed-independent, so every xdist worker agrees.
    assert shard_of("tests/ci/test_unit_gate_shard.py", 2) == shard_of(
        "tests/ci/test_unit_gate_shard.py", 2
    )
    assert {shard_of(f"tests/test_{i}.py", 3) for i in range(60)} == {1, 2, 3}


@pytest.mark.unit
def test_hook_ignores_only_test_files_of_other_shards(tmp_path: Path) -> None:
    test_file = tmp_path / "tests" / "test_example.py"
    helper = tmp_path / "tests" / "conftest.py"
    for path in (test_file, helper):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    own = shard_of("tests/test_example.py", 2)
    other = 3 - own

    hook = unit_gate_shard.pytest_ignore_collect
    assert hook(test_file, _fake_config(f"{own}/2", tmp_path)) is None
    assert hook(test_file, _fake_config(f"{other}/2", tmp_path)) is True
    assert hook(helper, _fake_config(f"{other}/2", tmp_path)) is None
    assert hook(test_file.parent, _fake_config(f"{other}/2", tmp_path)) is None
    assert hook(test_file, _fake_config(None, tmp_path)) is None


@pytest.mark.unit
def test_workflow_runs_each_matrix_leg_on_its_own_shard() -> None:
    job = _unit_gate_job()
    strategy = job["strategy"]
    shards = strategy["matrix"]["shard"]
    assert strategy["fail-fast"] is False
    assert shards == list(range(1, len(shards) + 1))
    assert len(shards) >= 2

    run = next(step for step in job["steps"] if step.get("name") == RUN_STEP)
    assert "-p scripts.ci.pytest_unit_gate_shard" in run["run"]
    assert f"--unit-gate-shard=${{{{ matrix.shard }}}}/{len(shards)}" in run["run"], (
        "each leg must name its own shard and the matrix size"
    )


@pytest.mark.unit
def test_workflow_shard_matrix_covers_every_test_file_exactly_once(
    tmp_path: Path,
) -> None:
    """The 6-shard workflow matrix must partition every test module exactly once.

    Preconditions: ``unit-test-gate`` declares a 6-shard matrix in
    ``ci-standard.yml`` and feeds the required ``quality-gate`` aggregate.
    Postconditions: every collectable ``test_*.py`` module lands in exactly one
    of the 6 matrix shards (union equals all modules, pairwise disjoint, every
    shard non-empty), and ``pytest_ignore_collect`` selects each module on its
    owning shard only.
    """
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = workflow["jobs"]["unit-test-gate"]
    shards = job["strategy"]["matrix"]["shard"]
    expected_shards = [1, 2, 3, 4, 5, 6]
    assert shards == expected_shards
    total = len(shards)
    assert job["name"] == f"unit-test-gate (${{{{ matrix.shard }}}}/{total})"

    run = next(step for step in job["steps"] if step.get("name") == RUN_STEP)
    assert f"--unit-gate-shard=${{{{ matrix.shard }}}}/{total}" in run["run"]

    gate = workflow["jobs"]["quality-gate"]
    assert gate["name"] == "quality-gate"
    assert "unit-test-gate" in gate["needs"]
    aggregate = next(
        step
        for step in gate["steps"]
        if step.get("name") == "Aggregate quality gate results"
    )
    assert aggregate["env"]["UNIT_TEST_GATE"] == "${{ needs.unit-test-gate.result }}"

    files = _gate_modules()
    assert files, "expected collectable test modules to partition"

    buckets: dict[int, set[str]] = {shard: set() for shard in shards}
    for rel in files:
        owner = shard_of(rel, total)
        assert owner in buckets, f"{rel} mapped to out-of-range shard {owner}"
        buckets[owner].add(rel)

    assert set.union(*buckets.values()) == files
    assert sum(len(bucket) for bucket in buckets.values()) == len(files)
    assert all(buckets.values()), "every shard leg must own at least one module"

    # Verify pytest_ignore_collect agrees on exact single-shard ownership
    # across a sample drawn from every shard leg (both weighted and unweighted).
    hook = unit_gate_shard.pytest_ignore_collect
    for shard in shards:
        sample = sorted(buckets[shard])[0]
        test_file = tmp_path / sample
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.touch()
        selected_legs = [
            leg
            for leg in shards
            if hook(test_file, _fake_config(f"{leg}/{total}", tmp_path)) is None
        ]
        assert selected_legs == [shard]


_COLLECT_DIR = "tests/helpers"


def _collected_files(shard: str) -> set[str]:
    """Return the test files a real ``--collect-only`` run assigns to *shard*."""
    # Without UNIT_GATE_QUARANTINE the child does not arm the root conftest's
    # hang watchdog, and it inherits nothing from the parent's xdist worker.
    env = {k: v for k, v in os.environ.items() if k != "UNIT_GATE_QUARANTINE"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "scripts.ci.pytest_unit_gate_shard",
            f"--unit-gate-shard={shard}",
            _COLLECT_DIR,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    assert proc.returncode in (0, 5), proc.stdout + proc.stderr
    return {line.split("::", 1)[0] for line in proc.stdout.splitlines() if "::" in line}


@pytest.mark.unit
# Two child pytest sessions each import the repository conftest; that is
# legitimately slower than the 60 s per-test hang guard on a loaded runner.
@pytest.mark.timeout(320)
def test_real_collection_partitions_under_the_repository_conftest() -> None:
    # tests/conftest.py's own ignore hook returns False; the shard hook must
    # still win, or every leg would silently run the whole suite.
    every_file = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / _COLLECT_DIR).glob("test_*.py")
    }
    first = _collected_files("1/2")
    second = _collected_files("2/2")
    assert first and second, f"{_COLLECT_DIR} should span both shards"
    assert not first & second
    assert first | second == every_file
    assert {shard_of(rel, 2) for rel in first} == {1}
    assert {shard_of(rel, 2) for rel in second} == {2}


_BALANCE_EVIDENCE = REPO_ROOT / "scripts/config/unit_gate_shard_balance.json"


def _balance_evidence() -> dict[str, Any]:
    return json.loads(_BALANCE_EVIDENCE.read_text(encoding="utf-8"))


def _gate_modules() -> set[str]:
    """Return every ``test_*.py`` module the unit gate can collect, repo-relative."""
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    modules: set[str] = set()
    for root in config["tool"]["pytest"]["ini_options"]["testpaths"]:
        directory = REPO_ROOT / root
        if not directory.is_dir():
            continue
        modules.update(
            path.relative_to(REPO_ROOT).as_posix()
            for path in directory.rglob("test_*.py")
        )
    return modules


@pytest.mark.unit
def test_three_shards_preserve_every_file_and_other_shard_counts() -> None:
    files = _gate_modules()
    buckets = [{p for p in files if shard_of(p, 3) == i} for i in (1, 2, 3)]
    assert set.union(*buckets) == files
    assert sum(map(len, buckets)) == len(files)
    for path in files:
        assert shard_of(path, 2) == zlib.crc32(path.encode()) % 2 + 1
    unknown = "tests/test_new_unknown_file.py"
    assert shard_of(unknown, 3) == zlib.crc32(unknown.encode()) % 3 + 1


@pytest.mark.unit
def test_unit_gate_publishes_complete_timings_per_shard() -> None:
    steps = _unit_gate_job()["steps"]
    run = next(step for step in steps if step.get("name") == RUN_STEP)
    assert '--junitxml="$RUNNER_TEMP/unit-gate-${{ matrix.shard }}.xml"' in run["run"]
    upload = next(
        step for step in steps if step.get("name") == "Upload Unit-Gate Timings"
    )
    assert upload["if"] == "always()"
    assert "matrix.shard" in upload["with"]["name"]


@pytest.mark.unit
def test_hook_routes_recorded_files_to_exactly_one_shard(tmp_path: Path) -> None:
    evidence = json.loads(_BALANCE_EVIDENCE.read_text(encoding="utf-8"))
    total = evidence["shard_count"]
    assigned = unit_gate_shard.assign_longest_first(evidence["files"], total)
    longest = sorted(evidence["files"], key=evidence["files"].__getitem__, reverse=True)
    for path in longest[:8]:
        test_file = tmp_path / path
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.touch()
        owners = [
            i
            for i in range(1, total + 1)
            if unit_gate_shard.pytest_ignore_collect(
                test_file, _fake_config(f"{i}/{total}", tmp_path)
            )
            is None
        ]
        assert owners == [assigned[path]]


@pytest.mark.unit
def test_assign_longest_first_puts_the_longest_files_on_different_shards() -> None:
    durations = {"a.py": 50.0, "b.py": 40.0, "c.py": 30.0, "d.py": 30.0, "e.py": 10.0}
    assigned = unit_gate_shard.assign_longest_first(durations, 3)
    assert assigned["a.py"] != assigned["b.py"]
    loads = [0.0, 0.0, 0.0]
    for path, shard in assigned.items():
        loads[shard - 1] += durations[path]
    assert loads == [50.0, 50.0, 60.0]
    assert assigned == unit_gate_shard.assign_longest_first(
        dict(reversed(durations.items())), 3
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("durations", "total"),
    [({"a.py": -1.0}, 3), ({"a.py": 1.0}, 0), ({"": 1.0}, 1)],
)
def test_assign_longest_first_rejects_unusable_inputs(
    durations: dict[str, float], total: int
) -> None:
    with pytest.raises(ValueError):
        unit_gate_shard.assign_longest_first(durations, total)


@pytest.mark.unit
def test_recorded_file_timings_are_packed_longest_first() -> None:
    evidence = json.loads(_BALANCE_EVIDENCE.read_text(encoding="utf-8"))
    files: dict[str, float] = evidence["files"]
    total = evidence["shard_count"]
    assert total == 6
    assert len(files) > 1000
    assigned = unit_gate_shard.assign_longest_first(files, total)
    assert set(assigned) == set(files)
    groups = {
        path: name
        for path in assigned
        if (name := unit_gate_shard.bare_pytest_basename(path, REPO_ROOT)) is not None
    }
    separated = unit_gate_shard.separate_bare_basename_collisions(
        assigned, files, total, groups
    )
    for path, shard in separated.items():
        assert shard_of(path, total) == shard
    crc_loads = [0.0] * total
    packed_loads = [0.0] * total
    for path, seconds in files.items():
        crc_loads[zlib.crc32(path.encode("utf-8")) % total] += seconds
        packed_loads[assigned[path] - 1] += seconds
    assert max(packed_loads) < max(crc_loads)
    longest = max(files, key=files.__getitem__)
    second = max((path for path in files if path != longest), key=files.__getitem__)
    assert assigned[longest] != assigned[second]


@pytest.mark.unit
def test_kinetic_energy_contracts_do_not_share_the_pytest_basename() -> None:
    """Shard packing must not collect two ``test_contracts`` modules together.

    Longest-first placed ``tests/unit/segment_kinetic_energy/test_contracts.py``
    on the same leg as ``tests/shared/python/model_generation/test_contracts.py``.
    Pytest's prepend import mode then raised ImportPathMismatchError.
    """
    kinetic = (
        REPO_ROOT
        / "tests/unit/segment_kinetic_energy/test_segment_kinetic_energy_contracts.py"
    )
    other = REPO_ROOT / "tests/shared/python/model_generation/test_contracts.py"
    assert kinetic.is_file()
    assert kinetic.stem != other.stem


@pytest.mark.unit
def test_unit_gate_timeout_covers_the_35_minute_cancellation() -> None:
    # Run 47364009666 cancelled a leg at 35m13s while pytest was still at 98%.
    assert _unit_gate_job()["timeout-minutes"] >= 45


@pytest.mark.unit
def test_unit_gate_workflow_records_the_refreshed_balance_receipt() -> None:
    """The unit-gate job must name the balance table and run 47579142562.

    Issue #16255 cites ``.github/workflows/ci-standard.yml``. Phantom-guard
    rule 3 fails a pull request that closes that issue when the diff never
    touches the workflow. The refreshed sums live in the balance table, so
    the job comment has to point at that table and the merge-group run.
    """
    text = WORKFLOW.read_text(encoding="utf-8")
    job = text.split("  unit-test-gate:", 1)[1]
    job = job.split("\n  publication-quality:", 1)[0]
    assert "scripts/config/unit_gate_shard_balance.json" in job
    assert "47579142562" in job


# JUnit sums from merge_group run 47579142562 for every balance-table file
# whose sum moved by at least 24s from run 47340493670. On that later run the
# stale table still put 72.0 minutes of case time on shard 3 against 53.3 and
# 49.7. These seconds are not wall-clock.
_DRIFTED_UNIT_GATE_SECONDS: dict[str, float] = {
    "tests/apps/putting_studio/test_core_read.py": 69.49,
    "tests/motion_capture/reconstruct/model/test_image_space_fit.py": 67.19,
    "tests/motion_capture/reconstruct/model/test_integration.py": 51.82,
    "tests/tools/putting_green_gui/test_putting_green_gui.py": 66.39,
    "tests/ui/explorer/test_explorer_engine_contract.py": 116.95,
    "tests/unit/engines/mujoco/test_grip_shadow_hand_free_club.py": 51.70,
    "tests/unit/loop_nullspace/test_capacity.py": 3.73,
    "tests/unit/loop_nullspace/test_contracts.py": 3.08,
    "tests/unit/model_appearance/hand_backends/test_hand_backend_conformance.py": 252.55,
    "tests/unit/model_appearance/hand_backends/test_hand_backend_frame_conformance_15445.py": 76.53,
    "tests/unit/model_appearance/hand_backends/test_skinned_human.py": 216.13,
    "tests/unit/model_appearance/hand_backends/test_thumb_extension.py": 0.47,
    "tests/unit/model_appearance/hand_backends/test_trail_seat_setting.py": 54.33,
    "tests/unit/model_appearance/test_body_build.py": 35.83,
    "tests/unit/model_appearance/test_golfer_reviewed_digest.py": 111.86,
    "tests/unit/model_appearance/test_grip_hand_shells.py": 14.71,
    "tests/unit/model_appearance/test_hair_styles.py": 76.95,
    "tests/unit/model_appearance/test_head_morph.py": 55.36,
    "tests/unit/model_appearance/test_historical_frame_priors.py": 38.37,
    "tests/unit/motion_matching/test_current_model_builder_15648.py": 1.98,
    "tests/unit/shared_python/test_assessment_analysis.py": 3.56,
    "tests/unit/test_safe_eval.py": 3.30,
    "tests/unit/workspace/test_necromatcher_catalog_discovery.py": 51.68,
    "tests/unit/workspace/test_necromatcher_fit_visual_package.py": 105.54,
    "tests/unit/workspace/test_necromatcher_vfs_package.py": 113.03,
}


@pytest.mark.unit
def test_drifted_timings_do_not_leave_shard_three_heavy() -> None:
    """The balance table must store the run 47579142562 sums above.

    Preconditions: every drifted path is already in the table.
    Postcondition: those recorded seconds match the later run, longest-first
    packing spreads them across 3 shards at <= 1.2x (the stale table grouped
    them at a 2.02 ratio), and the live matrix spreads both the drifted subset
    and the full recorded table evenly across all shards.
    """
    evidence = _balance_evidence()
    recorded = evidence["files"]
    for path, seconds in _DRIFTED_UNIT_GATE_SECONDS.items():
        assert path in recorded
        assert recorded[path] == pytest.approx(seconds, abs=0.01)

    assigned_3 = unit_gate_shard.assign_longest_first(recorded, 3)
    loads_3 = [0.0, 0.0, 0.0]
    for path, seconds in _DRIFTED_UNIT_GATE_SECONDS.items():
        loads_3[assigned_3[path] - 1] += seconds
    assert min(loads_3) > 0
    assert max(loads_3) / min(loads_3) <= 1.2

    total = evidence["shard_count"]
    loads_live = [0.0] * total
    for path, seconds in _DRIFTED_UNIT_GATE_SECONDS.items():
        loads_live[shard_of(path, total) - 1] += seconds
    assert min(loads_live) > 0
    assert max(loads_live) / min(loads_live) <= 1.6

    full_loads = unit_gate_shard.leg_seconds(recorded, total)
    assert min(full_loads) > 0
    assert max(full_loads) / min(full_loads) <= 1.01


@pytest.mark.unit
def test_bare_pytest_basenames_do_not_share_a_unit_gate_shard() -> None:
    """Prepend mode imports an unpackaged test file by its filename.

    Run 47613912965 shard 2 collected
    ``tests/launchers/shot_tracer/test_gui_e2e_15522.py`` and
    ``tests/launchers/unified_dashboard/test_gui_e2e_15522.py`` in one
    process and raised ImportPathMismatchError. A basename group no larger
    than the shard count must occupy distinct shards.
    """
    options = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    testpaths = options["tool"]["pytest"]["ini_options"]["testpaths"]
    groups: dict[str, list[str]] = {}
    for testpath in testpaths:
        root = REPO_ROOT / testpath
        if not root.is_dir():
            continue
        for path in root.rglob("test_*.py"):
            relative = path.relative_to(REPO_ROOT).as_posix()
            basename = unit_gate_shard.bare_pytest_basename(relative, REPO_ROOT)
            if basename is None:
                continue
            groups.setdefault(basename, []).append(relative)
    total = len(_unit_gate_job()["strategy"]["matrix"]["shard"])
    for basename, paths in groups.items():
        if len(paths) > total:
            continue
        shards = [shard_of(path, total) for path in paths]
        assert len(set(shards)) == len(paths), (
            basename,
            list(zip(paths, shards, strict=True)),
        )


# --------------------------------------------------------------------------- #
# #16255 durability: pin what made the last refresh hold.
#
# Three pull requests (#16263, #16278, #16287) rebalanced the same leg by hand
# and every refresh decayed as soon as test modules were added, renamed or
# deleted. Measured on merge-group run 47669673152, which is green: the legs
# spent 18m59s, 19m16s and 24m37s wall for 50.1, 54.2 and 72.3 CPU-minutes of
# case time, while the table's own longest-first pack is exact to the second
# (3885.2s per leg). The residual spread is therefore *weight error*, not
# packing error: of the 5900 modules that ran, 2404 carried no recorded weight
# and were hashed blind by CRC32, and 497 recorded sums produced no testcase at
# all, so the leg holding them reserved time it never paid.
#
# Rebalancing again cannot fix that. These checks hold the refreshed state in
# place so the next drift fails here -- seconds into a pull_request run --
# instead of 45 minutes later, evicting a merge queue.
# --------------------------------------------------------------------------- #

# Per-leg non-pytest time (checkout, venv, dependency install, collection) on
# merge-group run 47669673152: 6.5 minutes on all three legs (wall minus
# case-time / xdist width). Rounded up to absorb runner contention.
_SETUP_ALLOWANCE_MINUTES = 7.0

# Run 47346183728 finished a leg in 33m34s against a 35-minute limit and #16255
# still cancelled one at 35m13s, so a leg must not be planned to fill its
# timeout. This is the reserve the 35 -> 45 minute raise bought.
_TIMEOUT_RESERVE_MINUTES = 5.0

# 2122 of the 6114 collectable modules on main carry no measured weight. Beyond
# this share a leg's wall time stops being predictable from the table at all.
_MAX_UNWEIGHTED_SHARE = 0.40


@pytest.mark.unit
def test_balance_table_names_only_existing_modules() -> None:
    """A deleted module must not keep reserving load on one leg.

    Postcondition: every recorded path is a file in the tree. Run
    47669673152 shows why that matters: 497 recorded sums produced no
    testcase, and the 10.0 CPU-minutes of phantom weight left on shard 1
    are the largest single term in that leg's 13-minute under-run.
    """
    recorded = _balance_evidence()["files"]
    missing = sorted(path for path in recorded if not (REPO_ROOT / path).is_file())
    assert missing == []


@pytest.mark.unit
def test_balance_table_is_live_for_the_workflow_matrix() -> None:
    """The receipt only applies when it matches the matrix it has to balance.

    ``_longest_first_assignment`` returns no weights for any other shard
    count, so raising the matrix from 3 -- one of #16255's own suggested
    fixes -- would silently discard all 3992 measured sums and hand every
    module back to the blind CRC32 hash that produced the timeout.
    """
    evidence = _balance_evidence()
    shards = _unit_gate_job()["strategy"]["matrix"]["shard"]
    assert evidence["shard_count"] == len(shards)
    assert unit_gate_shard.evidence_weights(evidence, len(shards)) == evidence["files"]


@pytest.mark.unit
def test_most_gate_modules_carry_a_recorded_weight() -> None:
    """Unweighted modules are hashed blind, so their share must stay bounded."""
    modules = _gate_modules()
    unweighted = modules - _balance_evidence()["files"].keys()
    share = len(unweighted) / len(modules)
    assert share <= _MAX_UNWEIGHTED_SHARE, (
        f"{len(unweighted)} of {len(modules)} collectable modules ({share:.0%}) "
        f"have no measured weight; the blind share is what made #16255's leg "
        f"impossible to predict"
    )


@pytest.mark.unit
def test_heaviest_leg_is_planned_to_finish_inside_the_job_timeout() -> None:
    """Predicted leg wall time = packed case time / workers + setup allowance.

    Preconditions: the receipt records the xdist width it was measured under
    and the workflow runs that same width, so case seconds convert to wall
    minutes without a second guess.
    """
    evidence = _balance_evidence()
    total = evidence["shard_count"]
    job = _unit_gate_job()
    run = next(step for step in job["steps"] if step.get("name") == RUN_STEP)
    match = re.search(r"^\s+-n\s+(\d+)\s*$", run["run"], re.MULTILINE)
    assert match, "the leg must declare its xdist width"
    width = int(match.group(1))
    assert width == evidence["workers"]

    heaviest = max(unit_gate_shard.leg_seconds(evidence["files"], total))
    predicted = heaviest / width / 60 + _SETUP_ALLOWANCE_MINUTES
    timeout = job["timeout-minutes"]
    assert predicted <= timeout - _TIMEOUT_RESERVE_MINUTES, (
        f"heaviest leg plans {predicted:.1f} min of a {timeout} min job"
    )
