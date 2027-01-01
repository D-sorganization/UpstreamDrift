"""Exception hierarchy for the Measured Prediction Loop (epic #17175).

Every scientific gate in this package raises one of these explicitly. The
gates must hold even when contract checking is globally relaxed, so nothing
here depends on a switchable assertion layer.
"""

from __future__ import annotations

__all__ = [
    "ContractError",
    "PreRegistrationError",
    "PredictionValidationError",
    "PrerequisiteError",
    "ScoringRefusedError",
    "SplitLeakError",
]


class PredictionValidationError(ValueError):
    """Base class for every refusal raised by the prediction-validation package."""


class ContractError(PredictionValidationError):
    """A record violates its declared schema or an invariant between its fields."""


class PreRegistrationError(PredictionValidationError):
    """The pre-registration is malformed, unsigned where a signature is required,
    or no longer matches its pinned digest."""


class SplitLeakError(PredictionValidationError):
    """Calibration and held-out data overlap, or a held-out record reached a fit."""


class PrerequisiteError(PredictionValidationError):
    """A prerequisite finding is unresolved or the prerequisite block is malformed."""


class ScoringRefusedError(PredictionValidationError):
    """Scoring was requested on inputs that the contract does not allow to be scored."""
