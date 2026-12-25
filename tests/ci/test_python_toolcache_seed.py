"""Contract tests for the fail-closed Python tool-cache seeding canary.

Fixtures are inert: fake interpreter trees built under ``tmp_path`` and a fake
``python3`` that only echoes pinned version/architecture values. No workflow is
executed and no network access is used.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "seed_python_tool_cache.sh"
MANIFEST = ROOT / "scripts" / "ci" / "python_toolcache_seed_manifest.txt"
WORKFLOWS = ROOT / ".github" / "workflows"
CANARY_WORKFLOW = WORKFLOWS / "ci-standard.yml"

FAKE_PYTHON = """\
#!/bin/bash
set -eu
if [[ "${1:-}" != "-c" ]]; then
  echo "fake interpreter only accepts -c" >&2
  exit 64
fi
printf '%s %s\\n' "${FAKE_PY_VERSION}" "${FAKE_PY_MACHINE}"
exit "${FAKE_PY_EXIT:-0}"
"""


def _bash() -> str:
    bash = shutil.which("bash")
    assert bash is not None, "Bash is required to exercise the seeding script"
    return bash


def _write_manifest(path: Path, version: str = "3.11", arch: str = "x64") -> Path:
    path.write_text(
        f"python_version={version}\narchitecture={arch}\n", encoding="utf-8"
    )
    return path


def _origin_tree(
    root: Path,
    version: str = "3.11.13",
    arch: str = "x64",
    *,
    machine: str = "x86_64",
    reported_version: str = "3.11.13",
    exit_code: str | None = None,
) -> Path:
    """Build ``<root>/Python/<version>/<arch>`` as a runner tool cache would."""
    interp = root / "Python" / version / arch
    (interp / "bin").mkdir(parents=True)
    (interp / "lib").mkdir(parents=True)
    fake = interp / "bin" / "python3"
    env = f"export FAKE_PY_VERSION={reported_version!r}\nexport FAKE_PY_MACHINE={machine!r}\n"
    if exit_code is not None:
        env += f"export FAKE_PY_EXIT={exit_code}\n"
    fake.write_text(f"#!/bin/bash\nset -eu\n{env}{FAKE_PYTHON}", encoding="utf-8")
    fake.chmod(0o755)
    (interp / "lib" / "site.py").write_text("SEED = True\n", encoding="utf-8")
    return interp


def _run(
    tmp_path: Path,
    *,
    source: Path | str | None = None,
    dest: Path | str | None = None,
    manifest: Path | str = MANIFEST,
    dockerenv: Path | str = "/nonexistent-dockerenv",
    staging: Path | str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    argv = [_bash(), str(SCRIPT), "--manifest", str(manifest)]
    if source is not None:
        argv += ["--source", str(source)]
    if dest is not None:
        argv += ["--dest", str(dest)]
    if staging is not None:
        argv += ["--staging", str(staging)]
    argv += ["--dockerenv", str(dockerenv)]
    run_env = {
        "PATH": os.defpath + ":/bin:/usr/bin",
        "HOME": str(tmp_path),
    }
    run_env.update(env or {})
    return subprocess.run(
        argv, env=run_env, capture_output=True, text=True, timeout=120
    )


# ---------------------------------------------------------------------------
# Branch shape: the canary must stay narrow.
# ---------------------------------------------------------------------------


def test_hard_link_seed_is_absent_from_every_workflow() -> None:
    """A hard-linked tree stays writable through the job path, so it is banned."""
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(WORKFLOWS.glob("*.yml"))
        if "cp -al" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_only_the_canary_workflow_references_the_seed() -> None:
    referencing = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(WORKFLOWS.glob("*.yml"))
        if "seed_python_tool_cache.sh" in path.read_text(encoding="utf-8")
    ]
    assert referencing == [CANARY_WORKFLOW.relative_to(ROOT).as_posix()]


def test_canary_seeds_exactly_one_job_and_it_precedes_setup_python() -> None:
    text = CANARY_WORKFLOW.read_text(encoding="utf-8")
    assert text.count("seed_python_tool_cache.sh") == 1
    seed_at = text.index("seed_python_tool_cache.sh")
    setup_at = text.index("uses: actions/setup-python@")
    assert seed_at < setup_at


def test_no_workflow_carries_the_legacy_inline_seed_block() -> None:
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(WORKFLOWS.glob("*.yml"))
        if "_src_tc=" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


# ---------------------------------------------------------------------------
# Manifest contract.
# ---------------------------------------------------------------------------


def test_shipped_manifest_names_approved_version_and_architecture() -> None:
    assert SCRIPT.is_file(), f"missing seeding script: {SCRIPT}"
    assert MANIFEST.is_file(), f"missing seed manifest: {MANIFEST}"
    fields = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            key, _, value = stripped.partition("=")
            fields[key.strip()] = value.strip()
    assert set(fields) == {"python_version", "architecture"}
    assert fields["python_version"].count(".") in (1, 2)
    assert fields["architecture"] in {"x64", "arm64"}


def test_missing_manifest_fails_closed(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        source=tmp_path / "cache",
        dest=tmp_path / "job" / "hostedtoolcache",
        manifest=tmp_path / "absent.txt",
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (manifest):" in result.stderr
    assert str(tmp_path / "absent.txt") in result.stderr


def test_malformed_manifest_fails_closed(tmp_path: Path) -> None:
    manifest = tmp_path / "bad.txt"
    manifest.write_text("python_version=latest\n", encoding="utf-8")
    result = _run(
        tmp_path,
        source=tmp_path / "cache",
        dest=tmp_path / "job" / "hostedtoolcache",
        manifest=manifest,
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (manifest):" in result.stderr


# ---------------------------------------------------------------------------
# Fail-closed controls.
# ---------------------------------------------------------------------------


def test_missing_seed_source_fails_closed_and_names_the_path(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (source-interpreter):" in result.stderr
    assert str(source / "Python" / "3.11") in result.stderr
    assert not (dest / "Python").exists()


def test_unreadable_source_fails_closed_without_a_partial_tree(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("permission fixtures are not enforceable as root")
    source = tmp_path / "cache"
    origin = _origin_tree(source)
    (origin / "lib" / "site.py").chmod(0o000)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    (origin / "lib" / "site.py").chmod(0o644)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (copy):" in result.stderr
    assert not (dest / "Python" / "3.11.13").exists()
    assert not list(
        Path(str(dest) + ".ud-seed-staging").parent.glob("*.ud-seed-staging")
    )


def test_staging_path_blocked_fails_closed(tmp_path: Path) -> None:
    """A staging root that cannot be created must not publish anything."""
    source = tmp_path / "cache"
    _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    blocker = Path(str(dest) + ".ud-seed-staging")
    blocker.write_text("not a directory\n", encoding="utf-8")
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (staging):" in result.stderr
    assert not (dest / "Python").exists()


def test_cross_device_staging_is_refused(tmp_path: Path) -> None:
    """Publishing must be an atomic rename, so staging must share dest's device."""
    ramdisk = Path("/dev/shm")
    if not ramdisk.is_dir():
        pytest.skip("no secondary filesystem available")
    source = tmp_path / "cache"
    _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    if os.stat(dest).st_dev == os.stat(ramdisk).st_dev:
        pytest.skip("/dev/shm shares the temporary-directory device")
    foreign = ramdisk / f"ud-17003-staging-{os.getpid()}"
    try:
        result = _run(
            tmp_path,
            source=source,
            dest=dest,
            staging=foreign,
            manifest=_write_manifest(tmp_path / "m.txt"),
        )
    finally:
        shutil.rmtree(foreign, ignore_errors=True)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (atomic-publish):" in result.stderr
    assert not (dest / "Python").exists()


def test_incomplete_destination_tree_is_not_trusted(tmp_path: Path) -> None:
    """A leftover partial tree at the destination is refused, never reused."""
    source = tmp_path / "cache"
    _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    partial = dest / "Python" / "3.11.13" / "x64" / "bin"
    partial.mkdir(parents=True)
    (partial / "python3").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (destination-reuse):" in result.stderr
    assert not (partial / ".ud-seed-complete").exists()


def test_existing_sibling_marker_is_not_trusted(tmp_path: Path) -> None:
    """A leftover <arch>.complete marker would make setup-python trust a tree
    this run did not verify, so it is refused like an existing tree."""
    source = tmp_path / "cache"
    _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    marker = dest / "Python" / "3.11.13" / "x64.complete"
    marker.parent.mkdir(parents=True)
    marker.write_text("3.11.13\n", encoding="utf-8")
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (destination-reuse):" in result.stderr
    assert str(marker) in result.stderr
    assert not (dest / "Python" / "3.11.13" / "x64").exists()


def test_reused_destination_path_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    manifest = _write_manifest(tmp_path / "m.txt")
    first = _run(tmp_path, source=source, dest=dest, manifest=manifest)
    assert first.returncode == 0, first.stderr
    second = _run(tmp_path, source=source, dest=dest, manifest=manifest)
    assert second.returncode != 0
    assert "PREREQUISITE MISSING (destination-reuse):" in second.stderr


def test_version_mismatch_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, reported_version="3.9.18")
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (version-verify):" in result.stderr
    assert "3.9.18" in result.stderr and "3.11" in result.stderr
    assert not (dest / "Python").exists()


def test_architecture_mismatch_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, machine="aarch64")
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (architecture-verify):" in result.stderr
    assert not (dest / "Python").exists()


def test_unrunnable_interpreter_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, exit_code="127")
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (version-verify):" in result.stderr
    assert not (dest / "Python").exists()


# ---------------------------------------------------------------------------
# Host versus container effective destination.
# ---------------------------------------------------------------------------


def _host_noop_run(tmp_path: Path, source: Path) -> subprocess.CompletedProcess[str]:
    """Run the seed with the host lane's effective destination == source root."""
    return _run(
        tmp_path,
        dest=source,
        dockerenv=tmp_path / "no-dockerenv",
        manifest=_write_manifest(tmp_path / "m.txt"),
        env={"RUNNER_TOOL_CACHE": str(source)},
    )


def _complete_marker(source: Path, version: str = "3.11.13") -> Path:
    marker = source / "Python" / version / "x64.complete"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{version}\n", encoding="utf-8")
    return marker


def test_host_effective_destination_is_the_shared_cache_and_seeds_nothing(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache"
    _origin_tree(source)
    _complete_marker(source)
    result = _host_noop_run(tmp_path, source)
    assert result.returncode == 0, result.stderr
    assert "UD-SEED no-op" in result.stdout
    assert not Path(str(source) + ".ud-seed-staging").exists()


def test_host_noop_without_any_approved_interpreter_fails_closed(
    tmp_path: Path,
) -> None:
    """The host no-op path must not report success when the cache has no 3.11 x64."""
    source = tmp_path / "cache"
    _origin_tree(source, version="3.10.14", reported_version="3.10.14")
    result = _host_noop_run(tmp_path, source)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (source-interpreter):" in result.stderr
    assert str(source / "Python" / "3.11") in result.stderr
    assert not Path(str(source) + ".ud-seed-staging").exists()


def test_host_noop_probes_the_shared_interpreter_version(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, reported_version="3.9.18")
    _complete_marker(source)
    result = _host_noop_run(tmp_path, source)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (version-verify):" in result.stderr
    assert "3.9.18" in result.stderr and "3.11" in result.stderr


def test_host_noop_probes_the_shared_interpreter_architecture(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, machine="aarch64")
    _complete_marker(source)
    result = _host_noop_run(tmp_path, source)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (architecture-verify):" in result.stderr


def test_host_noop_selects_the_highest_approved_patch_like_the_container_path(
    tmp_path: Path,
) -> None:
    """A no-op must resolve the same multi-patch winner the copy path publishes."""
    source = tmp_path / "cache"
    # The highest matching patch is valid; the lower one would fail the probe,
    # so a success proves the no-op resolved 3.11.13 first.
    _origin_tree(source, version="3.11.13", reported_version="3.11.13")
    _origin_tree(source, version="3.11.9", reported_version="3.9.18")
    _complete_marker(source)
    result = _host_noop_run(tmp_path, source)
    assert result.returncode == 0, result.stderr
    assert "3.11.13" in result.stdout


def test_host_noop_without_the_completion_marker_fails_closed(tmp_path: Path) -> None:
    """setup-python ignores a cached tool without <arch>.complete, then downloads."""
    source = tmp_path / "cache"
    _origin_tree(source)
    result = _host_noop_run(tmp_path, source)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (marker):" in result.stderr
    assert str(source / "Python" / "3.11.13" / "x64.complete") in result.stderr


def test_host_noop_marker_naming_another_version_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source)
    marker = _complete_marker(source)
    marker.write_text("3.10.14\n", encoding="utf-8")
    result = _host_noop_run(tmp_path, source)
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (marker):" in result.stderr


def test_host_noop_leaves_the_verified_cache_and_marker_untouched(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache"
    origin = _origin_tree(source)
    marker = _complete_marker(source)
    before = _tree_signature(origin)
    result = _host_noop_run(tmp_path, source)
    assert result.returncode == 0, result.stderr
    assert "UD-SEED no-op" in result.stdout
    assert _tree_signature(origin) == before
    assert marker.read_text(encoding="utf-8") == "3.11.13\n"
    assert not Path(str(source) + ".ud-seed-staging").exists()
    assert not (source / "Python" / "3.11.13" / "x64" / ".ud-seed-complete").exists()


def test_container_effective_destination_is_the_job_temp_cache(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache"
    _origin_tree(source)
    job_temp = tmp_path / "job"
    dockerenv = tmp_path / "dockerenv"
    dockerenv.write_text("", encoding="utf-8")
    result = _run(
        tmp_path,
        source=source,
        dockerenv=dockerenv,
        manifest=_write_manifest(tmp_path / "m.txt"),
        env={
            "RUNNER_TOOL_CACHE": str(source),
            "RUNNER_TEMP": str(job_temp),
        },
    )
    assert result.returncode == 0, result.stderr
    published = job_temp / "hostedtoolcache" / "Python" / "3.11.13" / "x64"
    assert (published / "bin" / "python3").is_file()
    assert (published / ".ud-seed-complete").is_file()
    # setup-python's tool cache only trusts an installed tool when the sibling
    # <arch>.complete marker exists next to the tool directory.
    marker = job_temp / "hostedtoolcache" / "Python" / "3.11.13" / "x64.complete"
    assert marker.is_file()
    assert marker.read_text(encoding="utf-8").strip() == "3.11.13"


def test_container_destination_without_runner_temp_fails_closed(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache"
    _origin_tree(source)
    dockerenv = tmp_path / "dockerenv"
    dockerenv.write_text("", encoding="utf-8")
    result = _run(
        tmp_path,
        source=source,
        dockerenv=dockerenv,
        manifest=_write_manifest(tmp_path / "m.txt"),
        env={"RUNNER_TOOL_CACHE": str(source)},
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (destination):" in result.stderr


# ---------------------------------------------------------------------------
# Isolation: the job must own its bytes.
# ---------------------------------------------------------------------------


def test_published_tree_is_not_hard_linked_to_the_origin(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    origin = _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode == 0, result.stderr
    copied = dest / "Python" / "3.11.13" / "x64"
    for path in sorted(copied.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        assert path.stat().st_nlink == 1, f"shared inode in seeded tree: {path}"
    assert (origin / "bin" / "python3").stat().st_nlink == 1


def test_origin_is_unchanged_after_the_job_writes_into_its_copy(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache"
    origin = _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    before = _tree_signature(origin)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode == 0, result.stderr
    copied = dest / "Python" / "3.11.13" / "x64"
    (copied / "lib" / "job_only.pth").write_text(
        "mutated by the job\n", encoding="utf-8"
    )
    copied_binary = copied / "bin" / "python3"
    copied_binary.write_text("#!/bin/bash\nexit 3\n", encoding="utf-8")
    copied_binary.chmod(0o700)
    assert _tree_signature(origin) == before
    assert not (origin / "lib" / "job_only.pth").exists()


def _tree_signature(root: Path) -> list[tuple[str, int, int]]:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            entries.append((path.relative_to(root).as_posix(), -1, -1))
            continue
        if path.is_file():
            stat = path.stat()
            entries.append(
                (path.relative_to(root).as_posix(), stat.st_ino, stat.st_size)
            )
    return entries


def test_successful_seed_reports_timings_and_leaves_no_staging(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache"
    _origin_tree(source)
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt"),
    )
    assert result.returncode == 0, result.stderr
    assert "UD-SEED published" in result.stdout
    assert "copy_ms=" in result.stdout and "total_ms=" in result.stdout
    assert not Path(str(dest) + ".ud-seed-staging").exists()


def test_exact_three_part_manifest_version_is_honoured(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, version="3.11.13", reported_version="3.11.13")
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt", version="3.11.13"),
    )
    assert result.returncode == 0, result.stderr
    assert (dest / "Python" / "3.11.13" / "x64" / ".ud-seed-complete").is_file()


def test_exact_pin_rejects_a_different_patch(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, version="3.11.13", reported_version="3.11.9")
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt", version="3.11.13"),
    )
    assert result.returncode != 0
    assert "PREREQUISITE MISSING (version-verify):" in result.stderr
    assert "3.11.13" in result.stderr
    assert not (dest / "Python").exists()


def test_series_manifest_picks_the_highest_approved_patch(tmp_path: Path) -> None:
    source = tmp_path / "cache"
    _origin_tree(source, version="3.11.9", reported_version="3.11.9")
    _origin_tree(source, version="3.11.13", reported_version="3.11.13")
    _origin_tree(source, version="3.10.14", reported_version="3.10.14")
    dest = tmp_path / "job" / "hostedtoolcache"
    dest.mkdir(parents=True)
    result = _run(
        tmp_path,
        source=source,
        dest=dest,
        manifest=_write_manifest(tmp_path / "m.txt", version="3.11"),
    )
    assert result.returncode == 0, result.stderr
    assert (dest / "Python" / "3.11.13" / "x64").is_dir()
    assert not (dest / "Python" / "3.11.9").exists()
    assert not (dest / "Python" / "3.10.14").exists()
