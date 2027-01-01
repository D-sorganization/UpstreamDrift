"""Typed render boundary. Hosts supply the renderer and its environment probe."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

IDENTIFIER = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"


def validate_next_action(action: str) -> str:
    """Validate and return a fixed next-action string for non-zero exits."""
    if not re.fullmatch(rf"fix-env|stop-and-file|use-successor {IDENTIFIER}", action):
        raise ValueError("Invalid next action")
    return action


class FleetRenderError(Exception):
    exit_code: int
    kinds: tuple[str, ...]
    default_action = "stop-and-file"

    def __init__(
        self,
        message: str,
        *,
        next_action: str | None = None,
        error_kind: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_kind = self.kinds[0] if error_kind is None else error_kind
        self.next_action = validate_next_action(
            self.default_action if next_action is None else next_action
        )
        successor = self.exit_code in (2, 5) and self.next_action.startswith(
            "use-successor "
        )
        if self.error_kind not in self.kinds or not (
            successor or self.next_action == self.default_action
        ):
            raise ValueError("Inconsistent render failure")


class InputSchemaError(FleetRenderError):
    exit_code, kinds = 2, ("input_schema",)


class CyclicConfigError(InputSchemaError):
    """Configuration exceeds the traversal contract."""


class EnvDriftError(FleetRenderError):
    exit_code, kinds = 3, ("env_drift", "asset_missing")
    default_action = "fix-env"


class RenderCrashError(FleetRenderError):
    exit_code, kinds = 4, ("render_crash",)


class QcGateError(FleetRenderError):
    exit_code, kinds = 5, ("qc_geometry", "qc_visual")


@dataclass(frozen=True, slots=True)
class ValidatedRenderConfig:
    backend: str
    tracer: str
    collar: str
    camera: str
    ball_pos_m: tuple[float, float, float]
    shaft_flex: str
    shaft_flex_cpm: float


@dataclass(frozen=True, slots=True)
class RenderRequest:
    preset: str
    commit: str
    backend: str
    config: ValidatedRenderConfig
    script_path: Path | None = None


@dataclass(frozen=True, slots=True)
class RenderResult:
    backend: str
    artifacts: tuple[str, ...]
    measurements: dict[str, object] | None = None


@runtime_checkable
class RenderBackendAdapter(Protocol):
    backend_name: str

    def check_environment(self) -> None:
        """Verify backend runner availability before rendering."""

    def render(self, request: RenderRequest) -> RenderResult:
        """Execute a validated render request and return its artifacts."""


class _Adapter:
    backend_name: str

    def __init__(
        self,
        runner: Callable[[RenderRequest], RenderResult] | None = None,
        env_probe: Callable[[], bool] | None = None,
    ) -> None:
        self.runner = runner
        self.env_probe = env_probe

    def check_environment(self) -> None:
        """Ensure a host runner is bound and its environment probe succeeds."""
        if self.runner is None or (self.env_probe is not None and not self.env_probe()):
            raise EnvDriftError(self.backend_name)

    def render(self, request: RenderRequest) -> RenderResult:
        """Dispatch the request to the bound runner with typed failure mapping."""
        if (
            request.backend != self.backend_name
            or request.config.backend != request.backend
        ):
            raise InputSchemaError("Backend mismatch")
        if self.runner is None:
            raise EnvDriftError(self.backend_name)
        try:
            return self.runner(request)
        except FleetRenderError:
            raise
        except (Exception, SystemExit) as exc:
            raise RenderCrashError(self.backend_name) from exc


class BlenderBackendAdapter(_Adapter):
    backend_name = "blender"


class MuJoCoBackendAdapter(_Adapter):
    backend_name = "mujoco"


class MatplotlibBackendAdapter(_Adapter):
    backend_name = "matplotlib"


DEFAULT_ADAPTERS: Mapping[str, RenderBackendAdapter] = {
    a.backend_name: a
    for a in (
        BlenderBackendAdapter(),
        MuJoCoBackendAdapter(),
        MatplotlibBackendAdapter(),
    )
}


def resolve_backend_adapter(
    name: str, registry: Mapping[str, RenderBackendAdapter] = DEFAULT_ADAPTERS
) -> RenderBackendAdapter:
    """Look up a registered backend adapter matching a known backend name."""
    adapter = registry.get(name)
    if name not in DEFAULT_ADAPTERS or adapter is None or adapter.backend_name != name:
        raise InputSchemaError("Unknown backend")
    return adapter
