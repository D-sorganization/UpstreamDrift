"""TDD tests for correct default path resolution in model registries (issue #2493).

Three bugs:
1. StandardModelManager computes suite_root as src/shared/ then appends "shared/urdf",
   producing src/shared/shared/urdf (double-shared).
2. src/shared/python/config/ModelRegistry defaults to "config/models.yaml" (relative),
   but the real manifest is at src/config/models.yaml.
3. The launcher must use the canonical registry even outside the repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


class TestStandardModelManagerPaths:
    """StandardModelManager must not produce double-shared path segments."""

    def test_default_models_dir_has_no_double_shared(self) -> None:
        """models_dir must not contain 'shared/shared' when constructed with defaults."""
        from src.shared.python.config.standard_models import StandardModelManager

        mgr = StandardModelManager()
        models_str = str(mgr.models_dir)
        assert (
            "shared" + ("/" if "/" in models_str else "\\") + "shared" not in models_str
        ), f"models_dir has double-shared segment: {mgr.models_dir}"

    def test_default_meshes_dir_has_no_double_shared(self) -> None:
        """meshes_dir must not contain 'shared/shared' when constructed with defaults."""
        from src.shared.python.config.standard_models import StandardModelManager

        mgr = StandardModelManager()
        meshes_str = str(mgr.meshes_dir)
        assert (
            "shared" + ("/" if "/" in meshes_str else "\\") + "shared" not in meshes_str
        ), f"meshes_dir has double-shared segment: {mgr.meshes_dir}"

    def test_default_config_file_under_models_dir(self) -> None:
        """config_file must be under models_dir (standard_models.yaml within the urdf tree)."""
        from src.shared.python.config.standard_models import StandardModelManager

        mgr = StandardModelManager()
        # config_file should be a child of models_dir, not in a double-shared subtree
        assert mgr.config_file.parent == mgr.models_dir, (
            f"config_file parent {mgr.config_file.parent} != models_dir {mgr.models_dir}"
        )


class TestSharedModelRegistryDefaultPath:
    """src/shared/python/config/ModelRegistry default config_path must point to src/config/models.yaml."""

    def test_default_config_path_is_absolute(self) -> None:
        """Default ModelRegistry() config_path must be absolute, not a bare relative string."""
        from src.shared.python.config.model_registry import ModelRegistry

        registry = ModelRegistry()
        assert registry.config_path.is_absolute(), (
            f"Default config_path is relative: {registry.config_path}. "
            "Relative paths break when the process CWD differs from the repo root."
        )

    def test_default_config_path_points_to_src_config_models_yaml(self) -> None:
        """Default ModelRegistry() must target src/config/models.yaml, not config/models.yaml."""
        from src.shared.python.config.model_registry import ModelRegistry

        registry = ModelRegistry()
        # The correct file lives under src/config/
        path_str = str(registry.config_path).replace("\\", "/")
        assert "src/config/models.yaml" in path_str, (
            f"Default config_path does not point to src/config/models.yaml: {registry.config_path}"
        )

    def test_default_config_path_file_exists(self) -> None:
        """Default ModelRegistry() config_path must exist on disk."""
        from src.shared.python.config.model_registry import ModelRegistry

        registry = ModelRegistry()
        assert registry.config_path.exists(), (
            f"Default config_path does not exist: {registry.config_path}"
        )


class TestLaunchersModelRegistryDefaultPath:
    """Check the launcher entry point after registry consolidation in #8976."""

    def test_launchers_default_resolves_to_src_config(self) -> None:
        """The launcher must instantiate the canonical registry and manifest."""
        from src.launchers.base import REPO_ROOT
        from src.launchers.launcher_constants import _lazy_load_model_registry
        from src.shared.python.config.model_registry import ModelRegistry

        factory = _lazy_load_model_registry()
        assert factory is ModelRegistry
        assert factory().config_path == REPO_ROOT / "src" / "config" / "models.yaml"

    def test_launchers_default_file_found_from_repo_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A launcher started elsewhere still loads the repository manifest."""
        from src.launchers.base import REPO_ROOT
        from src.launchers.launcher_constants import _lazy_load_model_registry

        monkeypatch.chdir(tmp_path)
        factory = _lazy_load_model_registry()
        registry = factory()
        manifest = REPO_ROOT / "src" / "config" / "models.yaml"
        assert manifest.is_file()
        assert registry.config_path.samefile(manifest)
        assert registry.models
