"""Placeholder :class:`TrainingJobRunner` for neural motion models (NM-11, #10626).

It validates a job's settings but refuses to run it: the training loops in
``neural_motion.proposals.train`` and ``neural_motion.baselines.train`` are not
connected yet, and a made-up loss curve must never pass for a trained model.
"""

from __future__ import annotations

from typing import Final

from ...config import TrainingConfig, TrainingFramework
from ...contracts import CancelToken, ProgressSink
from ...datasets import DatasetRegistry
from ...job import RunResult

KNOWN_NEURAL_MOTION_ENTRY_POINTS: Final[frozenset[str]] = frozenset(
    {
        "neural_motion:train_masked_proposals",
        "neural_motion:train_dynamics_baseline",
        "neural_motion:train_checkpoint_matrix",
    }
)


class NeuralMotionRunner:
    """Validates neural motion jobs; declines them until real training is connected.

    Args:
        dataset_registry: Optional :class:`DatasetRegistry` for dataset lookup.
    """

    KNOWN_ENTRY_POINTS = KNOWN_NEURAL_MOTION_ENTRY_POINTS
    framework: TrainingFramework = TrainingFramework.PYTORCH

    __slots__ = ("_dataset_registry",)

    def __init__(self, dataset_registry: DatasetRegistry | None = None) -> None:
        if dataset_registry is not None and not isinstance(
            dataset_registry, DatasetRegistry
        ):
            raise TypeError(
                f"dataset_registry must be a DatasetRegistry or None (got {type(dataset_registry).__name__})"
            )
        self._dataset_registry = dataset_registry

    def can_run(self, config: TrainingConfig) -> bool:
        """Decline every job, so a registry never picks this placeholder."""
        del config
        return False

    def prepare(self, config: TrainingConfig) -> None:
        """Validate environment, parameters, and directories before run.

        ``epochs`` and ``batch_size`` must be positive ``int`` values; ``bool``
        is refused explicitly because it subclasses ``int``.
        """
        hps = config.hyperparameters or {}

        if (
            "model_id" not in hps
            or not isinstance(hps["model_id"], str)
            or not hps["model_id"].strip()
        ):
            raise ValueError(
                "hyperparameters must specify a non-empty string 'model_id'"
            )

        # bool subclasses int, so a bare isinstance check would admit
        # epochs=True as a one-epoch run; mirror TrainingConfig._validate_optional_caps.
        for name, default in (("epochs", 10), ("batch_size", 32)):
            value = hps.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"hyperparameter {name!r} must be a positive integer, got {value!r}"
                )

        lr = hps.get("lr", 0.001)
        if not isinstance(lr, (int, float)) or lr <= 0.0:
            raise ValueError(f"hyperparameter 'lr' must be a positive float, got {lr}")

        config.output_dir.mkdir(parents=True, exist_ok=True)

        if config.dataset_id is not None and self._dataset_registry is not None:
            if not self._dataset_registry.has(config.dataset_id):
                available_ids = sorted(
                    d.dataset_id for d in self._dataset_registry.list()
                )
                raise KeyError(
                    f"dataset_id {config.dataset_id!r} not found in registry (available: {available_ids})"
                )

    def run(
        self,
        config: TrainingConfig,
        *,
        progress: ProgressSink,
        cancel: CancelToken,
    ) -> RunResult:
        """Refuse the job.

        Raises:
            RuntimeError: Always, because no training loop is connected.
        """
        del progress, cancel
        raise RuntimeError(
            f"{config.entry_point!r} is not connected to a training loop; "
            "nothing was trained"
        )
