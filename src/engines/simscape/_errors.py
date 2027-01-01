"""Error hierarchy for the Simscape adapter skeleton.

All errors subclass :class:`src.shared.python.core.error_utils.SimulationError`
so that callers using the platform-wide simulation-error handling continue to
function uniformly across engines.

The MATLAB-specific subclasses defined in
``option4_python_bridge/INTERFACES.md`` (``EngineStartupError``,
``LicenseError``, ``ModelLoadError``) live closer to the MATLAB Engine call
site and will land alongside issue #4006. The skeleton needs only the
three errors below, which are all that the lifecycle layer can raise.
"""

from __future__ import annotations

from src.shared.python.core.error_utils import SimulationError

__all__ = [
    "SimscapeChannelUnavailableError",
    "SimscapeEngineStartupError",
    "SimscapeModelNotFoundError",
    "SimscapeNotInstalledError",
    "SimscapeSimulationError",
    "SimscapeStateError",
    "SimscapeUnsupportedOperationError",
]


class SimscapeNotInstalledError(SimulationError):
    """Raised when ``matlab.engine`` is required but not importable.

    The skeleton never tries to import ``matlab.engine``; this error is
    reserved for code paths that genuinely require the MATLAB Engine API
    (i.e. :meth:`SimscapeAdapter.step` and
    :meth:`SimscapeAdapter.simulate_with_coefficients`, both of which are
    deferred to #4006).
    """

    def __init__(self, hint: str | None = None) -> None:
        message = (
            "MATLAB Engine for Python is not installed. "
            "Install with `python -m pip install matlabengine` matching the "
            "host MATLAB release; see option4_python_bridge/INSTALLATION.md."
        )
        if hint:
            message = f"{message} ({hint})"
        super().__init__(message)


class SimscapeModelNotFoundError(SimulationError):
    """Raised when the requested .slx model or its metadata cannot be found."""

    def __init__(self, path: str, *, reason: str | None = None) -> None:
        self.path = path
        message = f"Simscape model not found: {path}"
        if reason:
            message = f"{message} ({reason})"
        super().__init__(message)


class SimscapeSimulationError(SimulationError):
    """Raised when a Simscape simulation fails on the MATLAB side.

    Wraps integrator divergence, missing-block errors, and any
    ``MException`` propagated from the MATLAB Engine. The original
    MATLAB error id and traceback are preserved on the instance.
    """

    def __init__(
        self,
        message: str,
        *,
        matlab_error_id: str = "",
        matlab_traceback: str = "",
    ) -> None:
        self.matlab_error_id = matlab_error_id
        self.matlab_traceback = matlab_traceback
        super().__init__(message)


class SimscapeEngineStartupError(SimulationError):
    """Raised when ``matlab.engine.start_matlab`` fails or times out.

    Includes license-checkout failures (``MATLAB:license:*``) and the
    case where the engine process dies mid-call. The ``matlab_error_id``
    attribute carries the MATLAB error identifier when one is available.
    """

    def __init__(
        self,
        message: str,
        *,
        matlab_error_id: str = "",
    ) -> None:
        self.matlab_error_id = matlab_error_id
        super().__init__(message)


class SimscapeChannelUnavailableError(SimulationError, RuntimeError):
    """Raised when the model cannot supply a requested physical channel.

    Unavailable is never zero: callers get this error with a reason instead
    of a zero vector. It is also a ``RuntimeError``, the platform's signal
    for an optional channel that is unavailable (the force API reports
    ``None``; the dataset recorder marks the channel missing).
    """

    def __init__(self, channel: str, *, reason: str) -> None:
        if not channel or not reason:
            raise ValueError("channel and reason must be non-empty")
        self.channel = channel
        self.reason = reason
        super().__init__(f"Simscape channel '{channel}' unavailable: {reason}")


class SimscapeStateError(SimulationError):
    """Raised when the adapter is asked to do something illegal for its state.

    Examples include calling :meth:`SimscapeAdapter.step` before the model has
    been loaded or after :meth:`SimscapeAdapter.close` has shut the engine
    down.
    """

    def __init__(
        self,
        operation: str,
        *,
        current_state: str,
        required_state: str,
    ) -> None:
        self.operation = operation
        self.current_state = current_state
        self.required_state = required_state
        message = (
            f"Cannot perform '{operation}' from state '{current_state}'; "
            f"required state is '{required_state}'."
        )
        super().__init__(message)


class SimscapeUnsupportedOperationError(SimulationError, RuntimeError):
    """Raised when an operation is deferred or unsupported by the adapter.

    Deferred means MATLAB-backed work that lands with #4006; unsupported means
    the operation cannot exist for this engine at all (a ``.slx`` archive is
    binary, so it has no string form). Either way the caller gets this error
    with the operation and reason instead of a placeholder value, so it cannot
    continue silently. It is also a ``RuntimeError``, the platform's signal for
    an optional capability that is unavailable.
    """

    def __init__(self, operation: str, *, reason: str) -> None:
        if not operation or not reason:
            raise ValueError("operation and reason must be non-empty")
        self.operation = operation
        self.reason = reason
        super().__init__(f"SimscapeAdapter.{operation} {reason}")
