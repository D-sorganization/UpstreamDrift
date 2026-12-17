import os
import sys
from unittest.mock import MagicMock, call, patch


class DummyHookInterface:
    def __init__(self, root, config):
        self.root = root
        self.config = config


sys.modules["hatchling"] = MagicMock()
sys.modules["hatchling.builders"] = MagicMock()
sys.modules["hatchling.builders.hooks"] = MagicMock()
sys.modules["hatchling.builders.hooks.plugin"] = MagicMock()
sys.modules["hatchling.builders.hooks.plugin.interface"] = MagicMock()
sys.modules[
    "hatchling.builders.hooks.plugin.interface"
].BuildHookInterface = DummyHookInterface  # type: ignore

import subprocess  # noqa: E402

import build_hooks  # noqa: E402
import pytest  # noqa: E402
from scripts.packaging.pinned_tools_provenance import (  # noqa: E402
    compute_tools_source_sha256,
)

pytestmark = pytest.mark.unit

_PINNED_TOOLS_SHA = "a" * 40


def test_build_hook_import_does_not_require_repo_root_on_python_path(
    tmp_path,
) -> None:
    """PEP 517 loads the custom hook by path without a source-root import."""
    hook_path = build_hooks.__file__
    code = f"""
import importlib.util
import sys
import types

module_names = (
    "hatchling",
    "hatchling.builders",
    "hatchling.builders.hooks",
    "hatchling.builders.hooks.plugin",
    "hatchling.builders.hooks.plugin.interface",
)
for name in module_names:
    sys.modules[name] = types.ModuleType(name)
sys.modules[module_names[-1]].BuildHookInterface = type("BuildHookInterface", (), {{}})
spec = importlib.util.spec_from_file_location("isolated_build_hooks", {hook_path!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.UIBuildHook.__name__)
"""

    result = subprocess.run(
        [sys.executable, "-P", "-c", code],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "UIBuildHook"


class DummyConfig:
    def __init__(self, root, config=None):
        self.root = root
        self.config = config or {}


@pytest.fixture(autouse=True)
def _canonical_tools_package_roots(tmp_path) -> None:
    """Model the pinned Tools submodule present in a normal checkout."""
    _write_package_file(tmp_path / "src" / "bunkershot3d", "__init__.py")
    tools_src = tmp_path / "vendor" / "ud-tools" / "src"
    canonical_python = tools_src / "shared" / "python"
    for package_name in ("sidekick", "chat", "chat_contracts"):
        (canonical_python / package_name).mkdir(parents=True)
    for package_name in ("sidekick", "chat"):
        (tools_src / package_name).mkdir(parents=True)
    (tools_src / "python" / "src" / "utils").mkdir(parents=True)
    (tools_src / "contracts.py").write_text("canonical", encoding="utf-8")
    _write_ownership_manifest(
        tmp_path, {"sidekick/fixture_extension.py": "UpstreamDrift"}
    )


def _write_package_file(root, relative: str, content: str = "canonical") -> None:
    path = root.joinpath(*relative.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_ownership_manifest(root, owners: dict[str, str]) -> None:
    """Create the constrained manifest shape consumed by the build hook."""
    path = root / "scripts" / "config" / "shared_python_ownership_exceptions.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["schema_version: 1", "paths:"]
    for relative, owner in owners.items():
        lines.extend(
            [
                f"  {relative}:",
                f"    owner: {owner}",
                "    rationale: test fixture",
                "    tracking_issue: 1",
                '    review_date: "2099-01-01"',
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _registered_packages(hook) -> dict[str, str]:
    build_data: dict = {}
    with patch(
        "build_hooks.subprocess.run",
        side_effect=_matching_tools_git_results(),
    ):
        hook._register_tools_packages("1.0.0", build_data)
    return build_data["force_include"]


def test_canonical_bunkershot_package_is_registered_at_top_level(tmp_path) -> None:
    """External installs must expose the repository's one canonical import root."""
    package_root = tmp_path / "src" / "bunkershot3d"
    _write_package_file(package_root, "__init__.py")
    _write_package_file(package_root, "postproc/__init__.py")
    _write_package_file(package_root, "postproc/wrench_trace.py")
    _write_package_file(package_root, "tests/test_forbidden.py")

    build_data: dict = {}
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    hook._register_upstream_packages("editable", build_data)

    registered = build_data["force_include"]
    assert registered[str(package_root / "__init__.py")] == ("bunkershot3d/__init__.py")
    assert registered[str(package_root / "postproc" / "wrench_trace.py")] == (
        "bunkershot3d/postproc/wrench_trace.py"
    )
    assert str(package_root / "tests" / "test_forbidden.py") not in registered


def _initialize_with_pinned_tools(hook, version: str, build_data: dict) -> None:
    with patch.object(
        build_hooks.UIBuildHook,
        "_validate_pinned_tools_checkout",
        return_value=True,
    ):
        hook.initialize(version, build_data)


def _matching_tools_git_results() -> list[subprocess.CompletedProcess]:
    gitlink_args = ["git", "ls-tree", "HEAD", "--", "vendor/ud-tools"]
    checkout_args = ["git", "-C", "vendor/ud-tools", "rev-parse", "HEAD"]
    status_args = [
        "git",
        "-C",
        "vendor/ud-tools",
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        "src/shared",
        "src/sidekick",
        "src/chat",
        "src/python/src/utils",
        "src/contracts.py",
    ]
    return [
        subprocess.CompletedProcess(
            gitlink_args,
            0,
            stdout=(f"160000 commit {_PINNED_TOOLS_SHA}\tvendor/ud-tools\n"),
            stderr="",
        ),
        subprocess.CompletedProcess(
            checkout_args,
            0,
            stdout=f"{_PINNED_TOOLS_SHA}\n",
            stderr="",
        ),
        subprocess.CompletedProcess(status_args, 0, stdout="", stderr=""),
    ]


def test_canonical_chat_and_sidekick_packages_are_registered(tmp_path) -> None:
    tools_src = tmp_path / "vendor" / "ud-tools" / "src"
    canonical_python = tools_src / "shared" / "python"
    _write_package_file(canonical_python, "sidekick/__init__.py")
    _write_package_file(canonical_python, "chat/__init__.py")
    _write_package_file(tools_src, "sidekick/__init__.py", "sidekick shim")
    _write_package_file(tools_src, "chat/__init__.py", "chat shim")

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert registered[str(canonical_python / "sidekick" / "__init__.py")] == (
        "shared/python/sidekick/__init__.py"
    )
    assert registered[str(canonical_python / "chat" / "__init__.py")] == (
        "shared/python/chat/__init__.py"
    )
    assert registered[str(tools_src / "sidekick" / "__init__.py")] == (
        "sidekick/__init__.py"
    )
    assert registered[str(tools_src / "chat" / "__init__.py")] == "chat/__init__.py"


def test_canonical_chat_contracts_dependency_is_registered(tmp_path) -> None:
    canonical_python = tmp_path / "vendor" / "ud-tools" / "src" / "shared" / "python"
    _write_package_file(canonical_python, "chat_contracts/conversation.py")

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert (
        registered[str(canonical_python / "chat_contracts" / "conversation.py")]
        == "shared/python/chat_contracts/conversation.py"
    )


def test_canonical_tools_dependency_closure_is_registered(tmp_path) -> None:
    tools_src = tmp_path / "vendor" / "ud-tools" / "src"
    _write_package_file(
        tools_src,
        "shared/python/import_aliases.py",
        "canonical aliases",
    )
    _write_package_file(tools_src, "shared/python/theme/__init__.py")
    _write_package_file(tools_src, "python/src/utils/logging_utils.py")

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert (
        registered[str(tools_src / "shared" / "python" / "import_aliases.py")]
        == "shared/python/import_aliases.py"
    )
    assert (
        registered[str(tools_src / "shared" / "python" / "theme" / "__init__.py")]
        == "shared/python/theme/__init__.py"
    )
    assert (
        registered[str(tools_src / "python" / "src" / "utils" / "logging_utils.py")]
        == "utils/logging_utils.py"
    )
    assert registered[str(tools_src / "contracts.py")] == "contracts.py"


def test_local_canonical_counterpart_is_ignored(tmp_path) -> None:
    canonical_python = tmp_path / "vendor" / "ud-tools" / "src" / "shared" / "python"
    local_python = tmp_path / "src" / "shared" / "python"
    relative = "sidekick/agent/core.py"
    _write_package_file(canonical_python, relative, "canonical")
    _write_package_file(local_python, relative, "stale local drift")

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert registered[str(canonical_python / relative)] == (f"shared/python/{relative}")
    assert str(local_python / relative) not in registered


def test_local_only_extension_is_included(tmp_path) -> None:
    local_python = tmp_path / "src" / "shared" / "python"
    relative = "sidekick/upstream_extension.py"
    _write_package_file(local_python, relative, "Upstream-only extension")
    _write_ownership_manifest(tmp_path, {relative: "UpstreamDrift"})

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert registered[str(local_python / relative)] == (f"shared/python/{relative}")


def test_unresolved_local_extension_is_not_force_included(tmp_path) -> None:
    """Unresolved production paths cannot silently enter the parent package."""
    local_python = tmp_path / "src" / "shared" / "python"
    relative = "sidekick/pending_owner.py"
    _write_package_file(local_python, relative, "needs ownership")
    _write_ownership_manifest(tmp_path, {relative: "Unresolved"})

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert str(local_python / relative) not in registered


def test_local_non_python_artifact_is_not_force_included(tmp_path) -> None:
    """Only manifest-governed source modules may extend a Tools package."""
    local_python = tmp_path / "src" / "shared" / "python"
    relative = "sidekick/process_calculators/runtime_requirements.txt"
    _write_package_file(local_python, relative, "not package source")

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert str(local_python / relative) not in registered


def test_unclassified_local_extension_fails_closed(tmp_path) -> None:
    """A local-only production path needs an explicit manifest decision."""
    local_python = tmp_path / "src" / "shared" / "python"
    _write_package_file(local_python, "chat/unclassified_extension.py")

    with pytest.raises(RuntimeError, match="lacks ownership classification"):
        _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))


def test_tools_package_registration_excludes_test_artifacts(tmp_path) -> None:
    canonical_python = tmp_path / "vendor" / "ud-tools" / "src" / "shared" / "python"
    local_python = tmp_path / "src" / "shared" / "python"
    artifacts = (
        canonical_python / "sidekick" / "tests" / "test_hidden.py",
        canonical_python / "chat" / "test_protocol.py",
        local_python / "sidekick" / "__pycache__" / "extension.pyc",
        local_python / "chat" / "tests" / "test_local.py",
    )
    for artifact in artifacts:
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("must not ship", encoding="utf-8")
    _write_package_file(canonical_python, "sidekick/runtime.py")

    registered = _registered_packages(build_hooks.UIBuildHook(str(tmp_path), {}))

    assert registered[str(canonical_python / "sidekick" / "runtime.py")] == (
        "shared/python/sidekick/runtime.py"
    )
    assert all(str(artifact) not in registered for artifact in artifacts)


def test_release_build_missing_canonical_vendor_fails_closed(tmp_path) -> None:
    missing_checkout = tmp_path / "missing-checkout"
    hook = build_hooks.UIBuildHook(str(missing_checkout), {})

    with pytest.raises(RuntimeError, match="Pinned Tools package roots") as error:
        hook._register_tools_packages("1.0.0", {})

    assert "sidekick" in str(error.value)
    assert "chat" in str(error.value)
    assert "shared" in str(error.value)
    assert "python/src/utils" in str(error.value)
    assert "contracts.py" in str(error.value)


@pytest.mark.parametrize("version", ["1.0.0", "editable"])
def test_missing_vendor_refusal_names_searched_root_and_remedy(
    tmp_path, monkeypatch, version: str
) -> None:
    """The refusal must say where it looked and how to fix it (#16701).

    The weekly heavy lane failed nine scheduled runs on the bare ``missing:``
    list before anyone saw that the job never fetched ``vendor/ud-tools``.
    """
    monkeypatch.setenv("CI", "true")
    missing_checkout = tmp_path / "missing-checkout"
    hook = build_hooks.UIBuildHook(str(missing_checkout), {})

    with pytest.raises(RuntimeError, match="Pinned Tools package roots") as error:
        hook._register_tools_packages(version, {})

    message = str(error.value)
    assert str(missing_checkout / "vendor" / "ud-tools" / "src") in message
    assert "./.github/actions/fetch-pinned-tools" in message
    assert "git submodule update --init vendor/ud-tools" in message


def test_missing_tools_roots_message_requires_a_missing_root(tmp_path) -> None:
    with pytest.raises(ValueError, match="missing"):
        build_hooks._missing_tools_roots_message(tmp_path, [])


def test_pinned_tools_validation_uses_fixed_git_commands(tmp_path) -> None:
    hook = build_hooks.UIBuildHook(str(tmp_path), {})

    with patch(
        "build_hooks.subprocess.run",
        side_effect=_matching_tools_git_results(),
    ) as run:
        hook._register_tools_packages("1.0.0", {})

    subprocess_contract = {
        "cwd": str(tmp_path),
        "check": True,
        "capture_output": True,
        "text": True,
    }
    assert run.call_args_list == [
        call(
            ["git", "ls-tree", "HEAD", "--", "vendor/ud-tools"],
            **subprocess_contract,
        ),
        call(
            ["git", "-C", "vendor/ud-tools", "rev-parse", "HEAD"],
            **subprocess_contract,
        ),
        call(
            [
                "git",
                "-C",
                "vendor/ud-tools",
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--",
                "src/shared",
                "src/sidekick",
                "src/chat",
                "src/python/src/utils",
                "src/contracts.py",
            ],
            **subprocess_contract,
        ),
    ]


@pytest.mark.parametrize(
    "status_output",
    [
        " M src/shared/python/chat/chat_dock_widget.py\n",
        "?? src/sidekick/untracked_runtime.py\n",
    ],
)
def test_dirty_relevant_pinned_tools_sources_fail_closed(
    tmp_path,
    status_output: str,
) -> None:
    """Tracked and untracked source drift invalidate package provenance."""
    results = _matching_tools_git_results()
    results[2] = subprocess.CompletedProcess(
        results[2].args,
        0,
        stdout=status_output,
        stderr="",
    )
    hook = build_hooks.UIBuildHook(str(tmp_path), {})

    with (
        patch("build_hooks.subprocess.run", side_effect=results),
        pytest.raises(RuntimeError, match="Pinned Tools package sources are not clean"),
    ):
        hook._register_tools_packages("1.0.0", {})


@pytest.mark.parametrize("version", ["1.0.0", "editable"])
def test_explicit_tools_gitlink_mismatch_always_fails_closed(
    tmp_path,
    monkeypatch,
    version: str,
) -> None:
    monkeypatch.delenv("CI", raising=False)
    mismatched_results = _matching_tools_git_results()
    mismatched_results[1] = subprocess.CompletedProcess(
        mismatched_results[1].args,
        0,
        stdout=f"{'b' * 40}\n",
        stderr="",
    )
    hook = build_hooks.UIBuildHook(str(tmp_path), {})

    with (
        patch("build_hooks.subprocess.run", side_effect=mismatched_results),
        pytest.raises(RuntimeError, match="does not match superproject gitlink"),
    ):
        hook._register_tools_packages(version, {})


@pytest.mark.parametrize(
    ("version", "ci"),
    [("1.0.0", False), ("editable", True)],
)
def test_release_or_ci_missing_tools_git_metadata_fails_closed(
    tmp_path,
    monkeypatch,
    version: str,
    ci: bool,
) -> None:
    monkeypatch.setenv("CI", "true" if ci else "false")
    hook = build_hooks.UIBuildHook(str(tmp_path), {})

    with (
        patch(
            "build_hooks.subprocess.run",
            side_effect=FileNotFoundError("secret subprocess detail"),
        ),
        pytest.raises(RuntimeError, match="git metadata unavailable") as error,
    ):
        hook._register_tools_packages(version, {})

    assert "secret subprocess detail" not in str(error.value)


def test_release_build_accepts_content_bound_container_provenance(
    tmp_path,
    monkeypatch,
) -> None:
    """An isolated Docker context may replace Git metadata, not verification."""
    tools_root = tmp_path / "vendor" / "ud-tools"
    monkeypatch.setenv("UPSTREAMDRIFT_TOOLS_GITLINK_SHA", _PINNED_TOOLS_SHA)
    monkeypatch.setenv(
        "UPSTREAMDRIFT_TOOLS_SOURCE_SHA256",
        compute_tools_source_sha256(tools_root),
    )
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    build_data: dict = {}

    with patch(
        "build_hooks.subprocess.run",
        side_effect=FileNotFoundError("Git metadata excluded from Docker context"),
    ):
        hook._register_tools_packages("1.0.0", build_data)

    assert build_data["force_include"]


def test_release_build_rejects_mismatched_container_source_digest(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("UPSTREAMDRIFT_TOOLS_GITLINK_SHA", _PINNED_TOOLS_SHA)
    monkeypatch.setenv("UPSTREAMDRIFT_TOOLS_SOURCE_SHA256", "b" * 64)
    hook = build_hooks.UIBuildHook(str(tmp_path), {})

    with (
        patch(
            "build_hooks.subprocess.run",
            side_effect=FileNotFoundError("Git metadata excluded from Docker context"),
        ),
        pytest.raises(RuntimeError, match="source digest does not match"),
    ):
        hook._register_tools_packages("1.0.0", {})


def test_editable_non_ci_missing_git_metadata_warns_and_skips(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    monkeypatch.delenv("CI", raising=False)
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    build_data: dict = {}

    with patch(
        "build_hooks.subprocess.run",
        side_effect=FileNotFoundError("secret subprocess detail"),
    ):
        hook._register_tools_packages("editable", build_data)

    assert build_data == {}
    assert "git metadata unavailable" in caplog.text
    assert "secret subprocess detail" not in caplog.text


def test_ui_build_hook_ci_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CI", "true")
    (tmp_path / "ui" / "dist").mkdir(parents=True)
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    _initialize_with_pinned_tools(hook, "1.0.0", {})
    # Should skip, no error


def test_ui_build_hook_skip_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SKIP_UI_BUILD", "1")
    (tmp_path / "ui" / "dist").mkdir(parents=True)
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    _initialize_with_pinned_tools(hook, "1.0.0", {})
    # Should skip, no error


def test_ui_build_hook_ci_env_without_bundle_fails(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CI", "true")
    hook = build_hooks.UIBuildHook(str(tmp_path), {})

    with pytest.raises(RuntimeError) as exc:
        hook.initialize("1.0.0", {})

    assert "UI bundle is missing" in str(exc.value)


def test_ui_build_hook_editable_ci_without_bundle_skips(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CI", "true")
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    _initialize_with_pinned_tools(hook, "editable", {})


@patch("build_hooks.subprocess.run")
def test_ui_build_hook_builds(mock_run, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("SKIP_UI_BUILD", raising=False)

    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    _initialize_with_pinned_tools(hook, "1.0.0", {})

    assert mock_run.call_count == 2
    mock_run.assert_any_call(
        (
            ["npm", "ci", "--legacy-peer-deps"]
            if os.name != "nt"
            else ["npm.cmd", "ci", "--legacy-peer-deps"]
        ),
        cwd=str(tmp_path / "ui"),
        check=True,
        capture_output=True,
        text=True,
    )


@patch("build_hooks.subprocess.run")
def test_ui_build_hook_fails(mock_run, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("SKIP_UI_BUILD", raising=False)

    mock_run.side_effect = subprocess.CalledProcessError(1, "npm")

    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    with pytest.raises(RuntimeError) as exc:
        hook.initialize("1.0.0", {})

    assert "UI build failed" in str(exc.value)


@patch("build_hooks.subprocess.run")
def test_ui_build_hook_missing_npm(mock_run, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("SKIP_UI_BUILD", raising=False)

    mock_run.side_effect = FileNotFoundError("npm")

    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    with pytest.raises(RuntimeError) as exc:
        hook.initialize("1.0.0", {})

    assert "npm not found" in str(exc.value)


def test_ui_dir_property(tmp_path):
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    assert hook._ui_dir == tmp_path / "ui"


def test_dist_dir_property(tmp_path):
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    assert hook._dist_dir == tmp_path / "ui" / "dist"


def test_force_ui_build_false_by_default(tmp_path):
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    assert hook._force_ui_build() is False


def test_force_ui_build_true_when_configured(tmp_path):
    hook = build_hooks.UIBuildHook(str(tmp_path), {"force_ui_build": True})
    assert hook._force_ui_build() is True


def test_npm_error_message_prefers_stderr():
    err = subprocess.CalledProcessError(
        1, "npm", stderr="stderr msg", output="stdout msg"
    )
    assert build_hooks.UIBuildHook._npm_error_message(err) == "stderr msg"


def test_npm_error_message_falls_back_to_stdout():
    err = subprocess.CalledProcessError(1, "npm", stderr="", output="stdout msg")
    assert build_hooks.UIBuildHook._npm_error_message(err) == "stdout msg"


def test_register_ui_bundle_force_includes_existing_bundle(tmp_path) -> None:
    """A present bundle must be force-included at the wheel's install root.

    ``packages = ["src"]`` narrows the wheel's file selection, so ``ui/dist``
    only ships when this registration runs (#8018, #9449).
    """
    dist_dir = tmp_path / "ui" / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html>", encoding="utf-8")
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    build_data: dict = {}

    hook._register_ui_bundle("1.0.0", build_data)

    assert build_data["force_include"] == {str(dist_dir): "ui/dist"}


def test_register_ui_bundle_warns_when_bundle_missing(tmp_path, caplog) -> None:
    """A missing bundle must warn instead of registering an absent source.

    This is the branch that let the v2.1.1 release produce a UI-less wheel, so
    ``tests/smoke/python_wheel`` asserts the payload on the built artifact
    (#9449).
    """
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    build_data: dict = {}

    with caplog.at_level("WARNING", logger="build_hooks"):
        hook._register_ui_bundle("1.0.0", build_data)

    assert build_data == {}
    assert "No UI bundle at" in caplog.text


def test_register_ui_bundle_skips_editable_installs(tmp_path) -> None:
    """Editable installs resolve ui/dist from the checkout, not site-packages."""
    dist_dir = tmp_path / "ui" / "dist"
    dist_dir.mkdir(parents=True)
    hook = build_hooks.UIBuildHook(str(tmp_path), {})
    build_data: dict = {}

    hook._register_ui_bundle("editable", build_data)

    assert build_data == {}


# ── #16701: a submodule-less CI checkout must resolve the pinned Tools roots ──


def _git(cwd, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


@pytest.fixture
def _local_git_identity(monkeypatch) -> None:
    """Allow file:// submodules and commits inside throwaway repositories."""
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.file.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "always")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "build-hook-test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "build-hook-test@example.invalid")


def _tools_origin(tmp_path):
    """Create a Tools repository holding every required package root."""
    origin = tmp_path / "tools-origin"
    for relative in (
        "src/shared/python/sidekick/__init__.py",
        "src/shared/python/chat/__init__.py",
        "src/shared/python/chat_contracts/__init__.py",
        "src/sidekick/__init__.py",
        "src/chat/__init__.py",
        "src/python/src/utils/__init__.py",
        "src/contracts.py",
    ):
        _write_package_file(origin, relative)
    _git(origin, "init", "-q")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "tools")
    return origin, _git(origin, "rev-parse", "HEAD")


def _ci_checkout(tmp_path, *, with_tools_gitlink: bool):
    """Clone a superproject without submodules, as actions/checkout does."""
    superproject = tmp_path / "superproject"
    _write_package_file(superproject / "src" / "bunkershot3d", "__init__.py")
    _write_ownership_manifest(
        superproject, {"sidekick/fixture_extension.py": "UpstreamDrift"}
    )
    _git(superproject, "init", "-q")
    pinned = None
    if with_tools_gitlink:
        origin, pinned = _tools_origin(tmp_path)
        _git(superproject, "submodule", "add", "-q", str(origin), "vendor/ud-tools")
    _git(superproject, "add", "-A")
    _git(superproject, "commit", "-q", "-m", "superproject")
    checkout = tmp_path / "ci-checkout"
    _git(
        tmp_path,
        "clone",
        "-q",
        "--no-recurse-submodules",
        str(superproject),
        str(checkout),
    )
    return checkout, pinned


@pytest.mark.usefixtures("_local_git_identity")
def test_ci_build_without_tools_checkout_fetches_the_pinned_gitlink(
    tmp_path, monkeypatch
) -> None:
    """The weekly heavy lane died here: CI install, empty vendor/ud-tools (#16701)."""
    monkeypatch.setenv("CI", "true")
    monkeypatch.delenv("UPSTREAMDRIFT_NO_TOOLS_AUTOFETCH", raising=False)
    checkout, pinned = _ci_checkout(tmp_path, with_tools_gitlink=True)
    tools_src = checkout / "vendor" / "ud-tools" / "src"
    assert not (tools_src / "contracts.py").exists()

    build_data: dict = {}
    hook = build_hooks.UIBuildHook(str(checkout), {})
    hook._register_tools_packages("1.0.0", build_data)

    assert _git(checkout / "vendor" / "ud-tools", "rev-parse", "HEAD") == pinned
    assert build_data["force_include"][str(tools_src / "contracts.py")] == (
        "contracts.py"
    )


@pytest.mark.usefixtures("_local_git_identity")
def test_ci_build_without_tools_gitlink_still_fails_closed(
    tmp_path, monkeypatch
) -> None:
    """With no pin recorded there is nothing exact to fetch, so refuse."""
    monkeypatch.setenv("CI", "true")
    checkout, _ = _ci_checkout(tmp_path, with_tools_gitlink=False)
    hook = build_hooks.UIBuildHook(str(checkout), {})

    with pytest.raises(RuntimeError, match="Pinned Tools package roots"):
        hook._register_tools_packages("1.0.0", {})


@pytest.mark.usefixtures("_local_git_identity")
def test_tools_autofetch_opt_out_keeps_the_strict_refusal(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("UPSTREAMDRIFT_NO_TOOLS_AUTOFETCH", "1")
    checkout, _ = _ci_checkout(tmp_path, with_tools_gitlink=True)
    hook = build_hooks.UIBuildHook(str(checkout), {})

    with pytest.raises(RuntimeError, match="Pinned Tools package roots"):
        hook._register_tools_packages("1.0.0", {})
    assert not (checkout / "vendor" / "ud-tools" / "src").exists()


def test_repository_records_the_pinned_tools_gitlink() -> None:
    """The fetch above is only exact while this repository pins Tools (#16701)."""
    repo_root = build_hooks.Path(build_hooks.__file__).resolve().parent
    fields = _git(repo_root, "ls-tree", "HEAD", "--", "vendor/ud-tools").split()
    assert fields[:2] == ["160000", "commit"], "vendor/ud-tools gitlink is missing"
    assert len(fields[2]) == 40
    gitmodules = (repo_root / ".gitmodules").read_text(encoding="utf-8")
    assert "path = vendor/ud-tools" in gitmodules
