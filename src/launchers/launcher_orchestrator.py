"""Domain-state orchestration for the UpstreamDrift launcher."""

from __future__ import annotations

from typing import Any

from src.launchers.launcher_constants import (
    REPOS_ROOT,
    _lazy_load_engine_manager,
    _lazy_load_model_registry,
    logger,
)
from src.launchers.ui_components import StartupResults
from src.shared.python.config.maturity_scale import filter_models_by_maturity
from src.shared.python.config.typed_settings import get_settings


class LauncherOrchestrator:
    """Coordinate launcher registry, engine, Docker, and model state."""

    def __init__(self) -> None:
        self.registry = None
        self.engine_manager = None
        self.docker_available = False
        self.available_models: dict[str, Any] = {}
        self.special_app_lookup: dict[str, Any] = {}

    def initialize_from_results(self, startup_results: StartupResults | None) -> None:
        """Initialize domain state from async startup results."""
        self.docker_available = (
            startup_results.docker_available if startup_results else False
        )
        self.init_registry(startup_results)
        self.init_engine_manager(startup_results)
        self.build_available_models()

    def init_registry(self, startup_results: StartupResults | None) -> None:
        """Initialize the model registry from startup results or lazy fallback.

        The lazy fallback runs only when *no* results were supplied. Results
        whose registry is ``None`` mean the async worker already failed or
        timed out on that phase; repeating the load on the GUI thread would
        re-block the very startup the worker was protecting (issue #8360).
        """
        if startup_results is not None:
            self.registry = startup_results.registry
            if self.registry is not None:
                logger.info("Using pre-loaded model registry from async startup")
            else:
                logger.warning(
                    "Async startup delivered no model registry; running degraded"
                )
            return

        try:
            registry_cls = _lazy_load_model_registry()
            self.registry = registry_cls(REPOS_ROOT / "src/config/models.yaml")
        except ImportError as exc:
            logger.error("Failed to load ModelRegistry: %s", exc)
            self.registry = None

    def init_engine_manager(self, startup_results: StartupResults | None) -> None:
        """Initialize the engine manager from startup results or lazy fallback.

        Mirrors :meth:`init_registry`: supplied results are authoritative,
        even when the worker's engine phase degraded to ``None``.
        """
        if startup_results is not None:
            self.engine_manager = startup_results.engine_manager
            if self.engine_manager is not None:
                logger.info("Using pre-loaded engine manager from async startup")
            else:
                logger.warning(
                    "Async startup delivered no engine manager; running degraded"
                )
            return

        try:
            engine_manager_cls, _ = _lazy_load_engine_manager()
            self.engine_manager = engine_manager_cls(REPOS_ROOT)
        except (RuntimeError, ValueError, OSError) as exc:
            logger.warning("Failed to initialize EngineManager: %s", exc)
            self.engine_manager = None

    def build_available_models(self) -> None:
        """Collect all known models and auxiliary applications."""
        logger.debug("Building available models from registry...")
        self.available_models.clear()
        self.special_app_lookup.clear()

        if not self.registry:
            logger.warning("No registry available - no models will be loaded")
            return

        all_models = filter_models_by_maturity(
            self.registry.get_all_models(), get_settings().min_maturity
        )
        logger.info("Registry returned %s models", len(all_models))

        for model in all_models:
            self.available_models[model.id] = model
            logger.debug("  Added model: %s (%s)", model.id, model.name)
            if model.type in ("special_app", "utility", "matlab_app"):
                self.special_app_lookup[model.id] = model

        logger.info(
            "Built available_models with %s entries",
            len(self.available_models),
        )

    def get_model(self, model_id: str) -> Any | None:
        """Retrieve a model or application by ID."""
        if model_id is None:
            raise ValueError("model_id must be provided")
        if model_id in self.available_models:
            return self.available_models[model_id]
        if self.registry:
            return self.registry.get_model(model_id)
        return None


class OrchestratorDelegationMixin:
    """Delegate launcher domain-state attributes to ``self.orchestrator``.

    Hosts (the launcher window) compose this mixin instead of restating every
    delegation property, keeping the window class focused on composition
    while existing attribute access (``launcher.docker_available`` etc.)
    keeps working unchanged.
    """

    orchestrator: LauncherOrchestrator

    @property
    def docker_available(self) -> bool:
        """Whether Docker is available for launching engine containers."""
        return self.orchestrator.docker_available

    @docker_available.setter
    def docker_available(self, value: bool) -> None:
        """Set whether Docker is available for launching engine containers."""
        self.orchestrator.docker_available = value

    @property
    def registry(self) -> Any:
        """Return the orchestrator's model registry."""
        return self.orchestrator.registry

    @registry.setter
    def registry(self, value: Any) -> None:
        """Set the orchestrator's model registry."""
        self.orchestrator.registry = value

    @property
    def engine_manager(self) -> Any:
        """Return the orchestrator's engine manager."""
        return self.orchestrator.engine_manager

    @engine_manager.setter
    def engine_manager(self, value: Any) -> None:
        """Set the orchestrator's engine manager."""
        self.orchestrator.engine_manager = value

    @property
    def available_models(self) -> dict:
        """Return the models the orchestrator has collected by ID."""
        return self.orchestrator.available_models

    @available_models.setter
    def available_models(self, value: dict) -> None:
        """Set the models the orchestrator has collected by ID."""
        self.orchestrator.available_models = value

    @property
    def special_app_lookup(self) -> dict:
        """Return auxiliary applications keyed by ID."""
        return self.orchestrator.special_app_lookup

    @special_app_lookup.setter
    def special_app_lookup(self, value: dict) -> None:
        """Set auxiliary applications keyed by ID."""
        self.orchestrator.special_app_lookup = value

    def _get_model(self, model_id: str) -> Any:
        """Return the model or application registered under ``model_id``."""
        return self.orchestrator.get_model(model_id)

    def get_model(self, model_id: str) -> Any:
        """Return the model or application registered under ``model_id``."""
        return self.orchestrator.get_model(model_id)
