"""Unit tests for NM-11 Neural Motion Runner and Registry Integration.

Governing Issue: #10626
Parent Epic: #10603
Prerequisites: #10618 (NM-03), #10623 (NM-08)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any
import pytest

from src.shared.python.training import (
    DatasetRegistry,
    ThreadingCancelToken,
    TrainingConfig,
    TrainingFramework,
    TrainingJobRunner,
)
from src.shared.python.training.runtime import (
    InMemoryProgressSink,
    NoRunnerAvailableError,
    PyTorchCVAERunner,
    RunnerRegistry,
)
from src.shared.python.training.runtime.adapters.neural_motion import (
    KNOWN_NEURAL_MOTION_ENTRY_POINTS,
    NeuralMotionRunner,
)

pytestmark = pytest.mark.unit


def _make_config(
    entry_point: str = "neural_motion:train_masked_proposals",
    dataset_id: str | None = None,
    output_dir: Path | None = None,
    hyperparameters: dict[str, Any] | None = None,
) -> TrainingConfig:
    return TrainingConfig(
        framework=TrainingFramework.PYTORCH,
        entry_point=entry_point,
        dataset_id=dataset_id,
        output_dir=output_dir or Path("/tmp/nm11_test_output"),
        hyperparameters=hyperparameters
        if hyperparameters is not None
        else {
            "model_id": "driven_double_pendulum",
            "epochs": 2,
            "lr": 0.001,
            "batch_size": 16,
            "latent_dim": 8,
        },
    )


def test_neural_motion_runner_conforms_to_protocol() -> None:
    """NeuralMotionRunner satisfies TrainingJobRunner protocol structurally."""
    runner = NeuralMotionRunner()
    assert isinstance(runner, TrainingJobRunner)
    assert runner.framework is TrainingFramework.PYTORCH


def test_runner_registry_multi_runner_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RunnerRegistry resolves different runners sharing TrainingFramework.PYTORCH."""
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object() if name == "torch" else None
    )
    registry = RunnerRegistry()
    cvae_runner = PyTorchCVAERunner()
    nm_runner = NeuralMotionRunner()

    registry.register(cvae_runner)
    registry.register(nm_runner)

    # CVAE config resolves to cvae_runner
    cvae_config = TrainingConfig(
        framework=TrainingFramework.PYTORCH,
        entry_point="motion_matching.inverse:train_inverse_cvae",
        output_dir=Path("/tmp/cvae"),
    )
    resolved_cvae = registry.resolve(cvae_config)
    assert isinstance(resolved_cvae, PyTorchCVAERunner)

    # The neural motion placeholder never takes a job
    with pytest.raises(NoRunnerAvailableError, match="declined"):
        registry.resolve(_make_config())

    # Unknown entry point raises NoRunnerAvailableError
    unknown_config = TrainingConfig(
        framework=TrainingFramework.PYTORCH,
        entry_point="unknown:train",
        output_dir=Path("/tmp/unknown"),
    )
    with pytest.raises(NoRunnerAvailableError):
        registry.resolve(unknown_config)


def test_can_run_declines_every_neural_motion_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No training loop is connected, so having torch changes nothing."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    runner = NeuralMotionRunner()
    for entry_point in KNOWN_NEURAL_MOTION_ENTRY_POINTS:
        assert runner.can_run(_make_config(entry_point=entry_point)) is False


def test_prepare_validates_hyperparameters(tmp_path: Path) -> None:
    """prepare rejects malformed or missing critical hyperparameters."""
    runner = NeuralMotionRunner()

    # Missing model_id
    bad_cfg = _make_config(output_dir=tmp_path / "out", hyperparameters={"epochs": 5})
    with pytest.raises(ValueError, match="model_id"):
        runner.prepare(bad_cfg)

    # Negative epochs
    bad_cfg2 = _make_config(
        output_dir=tmp_path / "out", hyperparameters={"model_id": "test", "epochs": -1}
    )
    with pytest.raises(ValueError, match="epochs"):
        runner.prepare(bad_cfg2)

    # Zero or negative learning rate
    bad_cfg3 = _make_config(
        output_dir=tmp_path / "out",
        hyperparameters={"model_id": "test", "epochs": 2, "lr": 0.0},
    )
    with pytest.raises(ValueError, match="lr"):
        runner.prepare(bad_cfg3)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("key", ["epochs", "batch_size"])
def test_prepare_rejects_bool_for_int_hyperparameters(
    tmp_path: Path, key: str, value: bool
) -> None:
    """prepare refuses bool for int hyperparameters (#17543).

    ``isinstance(True, int)`` is True, so before the guard ``epochs=True``
    passed admission and silently trained a single epoch.
    """
    runner = NeuralMotionRunner()
    bad_cfg = _make_config(
        output_dir=tmp_path / "out",
        hyperparameters={"model_id": "test", "lr": 0.001, key: value},
    )
    with pytest.raises(ValueError, match=key):
        runner.prepare(bad_cfg)


def test_prepare_accepts_plain_int_hyperparameters(tmp_path: Path) -> None:
    """The bool guard must not reject genuine ints."""
    runner = NeuralMotionRunner()
    cfg = _make_config(
        output_dir=tmp_path / "out",
        hyperparameters={
            "model_id": "test",
            "epochs": 3,
            "lr": 0.001,
            "batch_size": 8,
        },
    )
    runner.prepare(cfg)
    assert (tmp_path / "out").is_dir()


def test_prepare_resolves_dataset(tmp_path: Path) -> None:
    """prepare validates that dataset_id exists in DatasetRegistry."""
    dataset_registry = DatasetRegistry()
    runner = NeuralMotionRunner(dataset_registry=dataset_registry)

    # Missing dataset_id raises KeyError
    missing_cfg = _make_config(
        output_dir=tmp_path / "out", dataset_id="nonexistent_dataset"
    )
    with pytest.raises(KeyError, match="nonexistent_dataset"):
        runner.prepare(missing_cfg)


def test_run_refuses_and_invents_nothing(tmp_path: Path) -> None:
    """run raises, and leaves no metric, checkpoint or model card behind."""
    out_dir = tmp_path / "training_run"
    sink = InMemoryProgressSink()
    with pytest.raises(RuntimeError, match="nothing was trained"):
        NeuralMotionRunner().run(
            _make_config(output_dir=out_dir),
            progress=sink,
            cancel=ThreadingCancelToken(),
        )
    assert sink.metrics == ()
    assert not out_dir.exists()
