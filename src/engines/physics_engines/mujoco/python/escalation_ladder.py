"""WP4 scorecard contracts for externally measured rungs, not a simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.shared.python.data_io.c3d_loader import c3d_reader_class

RUNG_ORDER = (
    "rung1_id_ff",
    "rung2_implicitfast_pd",
    "rung3_windowed_cem",
    "rung4_terminal_fail",
)
RECEIPT_SCHEMA_VERSION = "wp4-scorecard/1"
_CPU_LIMITS_S = (math.inf, 120.0, 600.0)


class LadderValidationError(ValueError):
    """Invalid scorecard input or inconsistent verdict."""


class UnsupportedRungError(LadderValidationError):
    """Unknown or out-of-order measurement."""


class CorruptC3DInputError(LadderValidationError):
    """Missing or invalid motion capture data."""


def _nonnegative(value: object) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (float, int, np.integer, np.floating)
    ):
        raise LadderValidationError("expected a real scalar")
    try:
        number = float(value)
    except OverflowError as exc:
        raise LadderValidationError("scalar exceeds float64") from exc
    if not math.isfinite(number) or number < 0:
        raise LadderValidationError("expected a finite nonnegative scalar")
    return number


def _declared_frames(source: Path) -> int:
    """Check the original frame range before ezc3d repairs short recordings."""
    with source.open("rb") as stream:
        header = stream.read(512)
        if len(header) != 512 or header[0] < 2 or header[1] != 0x50:
            raise CorruptC3DInputError("invalid C3D header")
        stream.seek((header[0] - 1) * 512 + 3)
        processor = stream.read(1)
    if processor not in (b"T", b"U", b"V"):
        raise CorruptC3DInputError("unknown C3D processor")
    endian: Literal["big", "little"] = "big" if processor == b"V" else "little"
    first = int.from_bytes(header[6:8], endian)
    last = int.from_bytes(header[8:10], endian)
    return last - first + 1


def validate_c3d_file(path: Path | str) -> Path:
    """Read all frames through the shared reader before accepting a recording."""
    source = Path(path)
    if not source.is_file() or source.stat().st_size <= 512:
        raise CorruptC3DInputError("missing or truncated C3D")
    try:
        declared = _declared_frames(source)
        reader = c3d_reader_class()(source)
        meta = reader.get_metadata()
        if (
            not _nonnegative(meta.frame_rate)
            or meta.frame_count != declared
            or min(meta.frame_count, meta.marker_count) < 1
        ):
            raise CorruptC3DInputError("missing marker frames or rate")
        points = reader.points_dataframe()[["x", "y", "z", "residual"]].to_numpy()
        if (
            len(points) != meta.frame_count * meta.marker_count
            or not np.isfinite(points).all()
        ):
            raise CorruptC3DInputError("invalid marker frames")
        analog = reader.analog_dataframe()["value"].to_numpy()
        if meta.analog_count or analog.size:
            rate = _nonnegative(meta.analog_rate)
            samples = meta.frame_count * rate / meta.frame_rate
            if (
                not analog.size
                or not math.isclose(samples * meta.analog_count, analog.size)
                or not np.isfinite(analog).all()
            ):
                raise CorruptC3DInputError("invalid analog samples")
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
    ) as exc:
        raise CorruptC3DInputError(f"invalid C3D: {source}") from exc
    return source


def torque_metrics(tau_ff: NDArray[Any], tau_fb: NDArray[Any]) -> tuple[float, float]:
    """Return separate RMS joint torques in Nm across aligned time x joint arrays."""
    if tau_ff.ndim != 2 or not tau_ff.size or tau_ff.shape != tau_fb.shape:
        raise LadderValidationError("expected matching nonempty joint torque matrices")

    def rms(values: NDArray[Any]) -> float:
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise LadderValidationError("invalid joint torque")
        values = values.astype(np.float64)
        scale = _nonnegative(np.max(np.abs(values)))
        return (
            scale * math.sqrt(float(np.mean(np.square(values / scale))))
            if scale
            else 0.0
        )

    return rms(tau_ff), rms(tau_fb)


@dataclass(frozen=True, slots=True)
class PassGates:
    """Provisional thresholds. Rung 1 is feedforward only."""

    max_tracking_rms_rad: float = 0.05
    max_energy_drift_j: float = 2.5
    max_contact_residual_n: float = 25.0
    max_feedback_ratio: tuple[float, float, float] = (0.0, 0.25, 0.5)

    def __post_init__(self) -> None:
        limits = self.max_feedback_ratio
        if not isinstance(limits, tuple) or len(limits) != 3 or limits[0] != 0:
            raise LadderValidationError("expected three limits starting at zero")
        for value in (
            self.max_tracking_rms_rad,
            self.max_energy_drift_j,
            self.max_contact_residual_n,
            *limits,
        ):
            _nonnegative(value)


@dataclass(frozen=True, slots=True)
class RungOutcome:
    """Measured nonnegative magnitudes for one attempted rung."""

    rung_id: str
    tracking_rms_rad: float
    energy_drift_j: float
    contact_residual_n: float
    root_assist_n: float
    elapsed_cpu_s: float
    tau_ff_rms_nm: float
    tau_fb_rms_nm: float

    def __post_init__(self) -> None:
        if self.rung_id not in RUNG_ORDER[:3]:
            raise UnsupportedRungError("expected a measured rung")
        for metric in fields(self):
            if metric.name != "rung_id":
                _nonnegative(getattr(self, metric.name))

    @property
    def feedback_ratio(self) -> float:
        """Feedback RMS divided by feedforward RMS. Feedback alone always fails."""
        if not self.tau_ff_rms_nm:
            return math.inf if self.tau_fb_rms_nm else 0.0
        return float(self.tau_fb_rms_nm) / float(self.tau_ff_rms_nm)


def evaluate_pass_gates(out: RungOutcome, gates: PassGates) -> bool:
    """Apply the rung's CPU and feedback limits alongside physical thresholds."""
    index = RUNG_ORDER.index(out.rung_id)
    return bool(
        out.root_assist_n == 0
        and out.elapsed_cpu_s <= _CPU_LIMITS_S[index]
        and out.tracking_rms_rad <= gates.max_tracking_rms_rad
        and out.energy_drift_j <= gates.max_energy_drift_j
        and out.contact_residual_n <= gates.max_contact_residual_n
        and out.feedback_ratio <= gates.max_feedback_ratio[index]
    )


@dataclass(frozen=True, slots=True)
class LadderReceipt:
    """Scorecard only. Consistency does not establish measurement provenance."""

    schema_version: str
    rung_history: tuple[RungOutcome, ...]
    final_status: str
    winning_rung: str | None


_DEFAULT_GATES = PassGates()


def score_ladder(
    history: tuple[RungOutcome, ...], gates: PassGates = _DEFAULT_GATES
) -> LadderReceipt:
    """Require consecutive attempts through first pass or terminal failure."""
    if not isinstance(history, tuple) or not 1 <= len(history) <= 3:
        raise LadderValidationError("expected one to three attempted rungs")
    for index, out in enumerate(history):
        if not isinstance(out, RungOutcome) or out.rung_id != RUNG_ORDER[index]:
            raise UnsupportedRungError("rungs must follow RUNG_ORDER")
        if out.root_assist_n:
            raise LadderValidationError("root assistance forbidden")
        if evaluate_pass_gates(out, gates):
            if index != len(history) - 1:
                raise LadderValidationError("attempt after passing rung")
            return LadderReceipt(RECEIPT_SCHEMA_VERSION, history, "PASS", out.rung_id)
    if len(history) < 3:
        raise LadderValidationError("incomplete escalation")
    return LadderReceipt(RECEIPT_SCHEMA_VERSION, history, "FAIL", None)


def verify_receipt(
    receipt: LadderReceipt, *, expected_gates: PassGates = _DEFAULT_GATES
) -> bool:
    """Recompute the verdict from measurements and caller-trusted gates."""
    if not isinstance(receipt, LadderReceipt) or receipt != score_ladder(
        receipt.rung_history, expected_gates
    ):
        raise LadderValidationError("inconsistent scorecard")
    return True
