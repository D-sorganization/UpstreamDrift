# ARCHITECTURE_DEBT:
# This module historically exceeds standard length metrics and accumulates excessive domain responsibility.
# It requires domain-aware structural extraction to isolate its internal classes appropriately.

"""Generic recorder for PhysicsEngine compatible simulations.

Records state, control, and derived quantities for analysis and plotting.
Integrates GRF analysis and swing-plane wrench decomposition (Issue #761).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from src.shared.python.core.contracts import invariant
from src.shared.python.engine_core.interfaces import PhysicsEngine
from src.shared.python.logging_pkg.logging_config import get_logger

from ._recorder_analysis import _AnalysisMixin
from ._recorder_buffers import _BuffersMixin
from ._recorder_ground_reaction import _GroundReactionMixin
from ._recorder_playback import _PlaybackMixin
from ._recorder_recording import _RecordingMixin

logger = get_logger(__name__)


@invariant(lambda self: self.max_samples > 0, "max_samples must be positive")
@invariant(
    lambda self: self.current_idx <= self.current_capacity,
    "current_idx must not exceed current_capacity",
)
class GenericPhysicsRecorder(
    _BuffersMixin,
    _RecordingMixin,
    _AnalysisMixin,
    _PlaybackMixin,
    _GroundReactionMixin,
):
    """Records simulation data from a PhysicsEngine.

    PERFORMANCE FIX: Uses dynamic buffer sizing with growth factor
    to avoid over-allocation for short recordings.
    """

    def __init__(
        self,
        engine: PhysicsEngine,
        max_samples: int = 100000,
        initial_capacity: int = 1000,
    ) -> None:
        """Initialize recorder.

        Args:
            engine: The physics engine instance to record from.
            max_samples: Maximum allocation size for buffers.
            initial_capacity: Initial buffer size (grows dynamically).
        """
        if engine is None:
            raise ValueError("engine must be provided")
        self.engine = engine
        self.max_samples = max_samples
        self.initial_capacity = initial_capacity
        self.current_capacity = initial_capacity
        self.growth_factor = 1.5
        self.current_idx = 0
        self.is_recording = False
        self.run_id: str = self._generate_run_id()
        self.data: dict[str, Any] = {}
        self._buffers_initialized = False
        self._biomechanics_recorder: Any = None
        self._biomechanics_source: Any = None

        self.analysis_config = {
            "ztcf": False,
            "zvcf": False,
            "track_drift": False,
            "track_total_control": False,
            "induced_accel_sources": [],
        }

        self._reset_buffers()

    def set_analysis_config(self, config: dict[str, Any]) -> None:
        """Merge analysis settings and reallocate buffers when already allocated."""
        if config is None:
            raise ValueError("config must be provided")
        self.analysis_config.update(config)
        logger.info(f"Recorder analysis config updated: {self.analysis_config}")

        if self._buffers_initialized:
            self._ensure_buffers_allocated()

    def configure_biomechanics(self, binding: Any, source: Any = None) -> None:
        """Bind model anatomy before recording; source exposes link transforms."""
        from src.shared.python.biomechanics.model_bindings import TrajectoryRecorder

        if self.is_recording or self.current_idx:
            raise ValueError("Configure biomechanics before starting a fresh recording")
        source = self.engine if source is None else source
        if not callable(getattr(source, "get_link_transforms", None)):
            raise ValueError("Biomechanics source must expose get_link_transforms")
        self._biomechanics_recorder = TrajectoryRecorder(binding, self.max_samples)
        self._biomechanics_source = source

    def record_biomechanics(self, time: float) -> None:
        """Sample synchronized geometry through the public source protocol."""
        if self._biomechanics_recorder is not None:
            self._biomechanics_recorder.sample(time, self._biomechanics_source)

    def get_biomechanics_payload(self) -> dict[str, Any] | None:
        """Return calibrated samples, or None when no usable recording exists."""
        if self._biomechanics_recorder is None or self.current_idx < 2:
            return None
        return self._biomechanics_recorder.to_payload()

    def _ensure_buffers_allocated(self) -> None:
        """Allocate buffers for enabled analysis features if missing."""
        # Use existing joint velocity buffer to determine dimensions
        if self.data["joint_velocities"] is None:
            return  # Cannot allocate without knowing dimensions

        nv = self.data["joint_velocities"].shape[1]

        # Allocate ZTCF if missing
        if self.analysis_config["ztcf"] and self.data["ztcf_accel"] is None:
            self.data["ztcf_accel"] = np.zeros((self.max_samples, nv))
            logger.debug("Allocated ZTCF buffer dynamically.")

        # Allocate ZVCF if missing
        if (
            self.analysis_config["zvcf"]
            and self.data["zvcf_accel"] is None
            and self.zvcf_refusal is None
        ):
            self.data["zvcf_accel"] = np.zeros((self.max_samples, nv))
            logger.debug("Allocated ZVCF buffer dynamically.")

        # Allocate Drift if missing
        if self.analysis_config["track_drift"] and self.data["drift_accel"] is None:
            self.data["drift_accel"] = np.zeros((self.max_samples, nv))
            logger.debug("Allocated Drift buffer dynamically.")

        # Allocate Control if missing
        if (
            self.analysis_config["track_total_control"]
            and self.data["control_accel"] is None
        ):
            self.data["control_accel"] = np.zeros((self.max_samples, nv))
            logger.debug("Allocated Control buffer dynamically.")

        # Allocate Induced Accel sources if missing
        sources = cast(list[int], self.analysis_config["induced_accel_sources"])
        for idx in sources:
            if idx not in self.data["induced_accelerations"]:
                self.data["induced_accelerations"][idx] = np.zeros(
                    (self.max_samples, nv)
                )
                logger.debug(f"Allocated Induced Accel buffer for source {idx}.")

    def _reset_buffers(self) -> None:
        """Initialize or reset data buffers.

        Note: Array dimensions are determined on first record_step() call
        when we have access to actual state dimensions.

        PERFORMANCE FIX: Uses initial_capacity instead of max_samples for allocation.
        """
        self.current_idx = 0
        self.current_capacity = self.initial_capacity
        self._buffers_initialized = False
        self.zvcf_refusal = None
        self.data = {
            # Scalars (pre-allocated with initial capacity)
            "times": np.zeros(self.current_capacity),
            "kinetic_energy": np.zeros(self.current_capacity),
            "potential_energy": np.zeros(self.current_capacity),
            "total_energy": np.zeros(self.current_capacity),
            "club_head_speed": np.zeros(self.current_capacity),
            # Arrays (initialized on first record)
            "joint_positions": None,
            "joint_velocities": None,
            "joint_accelerations": None,
            "joint_torques": None,
            "actuator_powers": None,
            "angular_momentum": None,
            "club_head_position": None,
            "cop_position": None,
            "com_position": None,
            "ground_forces": None,
            "ground_moments": None,
            # Storage for computed analyses (Real-time or Post-hoc)
            "ztcf_accel": None,
            "zvcf_accel": None,
            "drift_accel": None,
            "control_accel": None,
            "induced_accelerations": {},  # Map source_idx -> ndarray
            # Legacy/Post-hoc storage
            "counterfactuals": {},  # Map name -> (times, data)
        }
        self._reset_ground_reaction()

    def _initialize_array_buffers(self, q: np.ndarray, v: np.ndarray) -> None:
        """Initialize array buffers with proper dimensions on first record.

        Args:
            q: Position state vector
            v: Velocity state vector
        """
        if q is None:
            raise ValueError("q must be provided")
        nq = len(q)
        nv = len(v)

        # PERFORMANCE FIX: Use current_capacity instead of max_samples
        self.data["joint_positions"] = np.zeros((self.current_capacity, nq))
        self.data["joint_velocities"] = np.zeros((self.current_capacity, nv))
        self.data["joint_accelerations"] = np.zeros((self.current_capacity, nv))
        self.data["joint_torques"] = np.zeros((self.current_capacity, nv))
        self.data["actuator_powers"] = np.zeros((self.current_capacity, nv))
        self.data["angular_momentum"] = np.zeros((self.current_capacity, 3))
        self.data["club_head_position"] = np.zeros((self.current_capacity, 3))
        self.data["cop_position"] = np.zeros((self.current_capacity, 3))
        self.data["com_position"] = np.zeros((self.max_samples, 3))
        self.data["ground_forces"] = np.zeros((self.max_samples, 3))
        self.data["ground_moments"] = np.zeros((self.max_samples, 3))

        # Real-time analysis buffers
        if self.analysis_config["ztcf"]:
            self.data["ztcf_accel"] = np.zeros((self.max_samples, nv))
        if self.analysis_config["zvcf"]:
            self.data["zvcf_accel"] = np.zeros((self.max_samples, nv))
        if self.analysis_config["track_drift"]:
            self.data["drift_accel"] = np.zeros((self.max_samples, nv))
        if self.analysis_config["track_total_control"]:
            self.data["control_accel"] = np.zeros((self.max_samples, nv))

        # Individual induced accelerations
        sources = cast(list[int], self.analysis_config["induced_accel_sources"])
        for idx in sources:
            self.data["induced_accelerations"][idx] = np.zeros((self.max_samples, nv))

        self._buffers_initialized = True
        logger.debug(
            f"Initialized recorder buffers: nq={nq}, nv={nv}, max_samples={self.max_samples}"
        )

    def _generate_run_id(self) -> str:
        import uuid

        return str(uuid.uuid4())

    def start(self) -> None:
        """Begin recording samples into the allocated buffers."""
        self.is_recording = True
        logger.info("Recording started.")

    def stop(self) -> None:
        """Stop recording; recorded samples stay available until reset."""
        self.is_recording = False
        logger.info("Recording stopped. Recorded %d frames.", self.current_idx)

    def reset(self) -> None:
        """Clear recorded data and biomechanics state under a fresh run id."""
        self._reset_buffers()
        self.run_id = self._generate_run_id()
        if self._biomechanics_recorder is not None:
            from src.shared.python.biomechanics.model_bindings import TrajectoryRecorder

            binding = self._biomechanics_recorder.binding
            self._biomechanics_recorder = TrajectoryRecorder(binding, self.max_samples)
        logger.info("Recorder reset.")


__all__ = ["GenericPhysicsRecorder"]
