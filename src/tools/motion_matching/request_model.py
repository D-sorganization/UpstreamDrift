"""Pure-stdlib request model and option constants for Motion Matching (#17252).

Extracted from :mod:`src.tools.motion_matching.pipeline` so the headless tool
contract and API route registry can validate requests without importing
OpenCV, SciPy, pandas, Matplotlib, or PyQt6.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FULL_BODY = REPO_ROOT / "docs/development/full_body_models"

CAPTURES = ("driver", "iron", "owner")
CLUBS = ("driver", "iron7")
CLUB_FOR_CAPTURE = {"driver": "driver", "iron": "iron7", "owner": "driver"}
BACKENDS = ("mujoco", "drake", "pinocchio", "opensim", "pink")
IK_BACKENDS = ("lm", "mujoco-minimize")
TRACKING_BACKENDS = ("kkt", "mj-inverse")
STEP_MODES = ("physical", "projection")
SOLVERS = ("quadprog",)
NEURAL_MODES = ("classical", "preview", "verified")

_NEURAL_MODE_ALIASES = {
    "classical": "classical",
    "classical only": "classical",
    "classical_only": "classical",
    "preview": "preview",
    "neural preview": "preview",
    "neural_preview": "preview",
    "verified": "verified",
    "neural verified": "verified",
    "neural_verified": "verified",
}


@dataclass(frozen=True)
class MatchRequest:
    """One matching run: which capture, which club, which subject."""

    capture: str
    club: str
    stature_m: float = 1.71
    mass_kg: float = 78.0
    trunk_scale: float = 1.15
    arm_scale: float = 1.10
    shoulder_scale: float = 1.0
    output_name: str | None = None
    free_wrists: bool = False
    bound_wrists: bool = False
    fit_closure: bool = False
    zmp_filter: bool = False
    shooting_fit: int = 0
    shooting_gain: float = 0.7
    cutoff_hz: float | None = None
    backend: str = "mujoco"
    ik_backend: str = "lm"
    tracking: str = "kkt"
    step_mode: str = "physical"
    solver: str = "quadprog"
    output_root: Path | str | None = None
    native_path: Path | str | None = None
    osim_path: Path | str | None = None
    candidate_path: Path | str | None = None
    neural_mode: str = "classical"
    neural_model: str = "driven_double_pendulum"
    allow_fallback: bool = True
    checkpoint_path: Path | str | None = None

    def __post_init__(self) -> None:
        if self.capture not in CAPTURES:
            raise ValueError(f"Capture must be one of {CAPTURES}")
        if self.club not in CLUBS:
            raise ValueError(f"Club must be one of {CLUBS}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if self.ik_backend not in IK_BACKENDS:
            raise ValueError(f"ik_backend must be one of {IK_BACKENDS}")
        if self.tracking not in TRACKING_BACKENDS:
            raise ValueError(f"tracking must be one of {TRACKING_BACKENDS}")
        if self.backend != "mujoco" and self.ik_backend != "lm":
            raise ValueError("Native IK backends require backend=mujoco")
        if self.backend != "mujoco" and self.tracking != "kkt":
            raise ValueError("mj-inverse tracking requires backend=mujoco")
        if self.backend == "pink" and self.ik_backend != "lm":
            raise ValueError("Pink backend cannot use native MuJoCo IK")
        if self.backend == "pink" and self.tracking != "kkt":
            raise ValueError("Pink backend cannot use mj-inverse tracking")
        if self.step_mode not in STEP_MODES:
            raise ValueError(f"step_mode must be one of {STEP_MODES}")
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}")
        for value in (
            self.stature_m,
            self.mass_kg,
            self.trunk_scale,
            self.arm_scale,
            self.shoulder_scale,
        ):
            if not value > 0:
                raise ValueError("Subject values and scale factors must be positive")
        if self.free_wrists and self.bound_wrists:
            raise ValueError("Cannot specify both free_wrists and bound_wrists")
        if not isinstance(self.shooting_fit, int) or self.shooting_fit < 0:
            raise ValueError("shooting_fit iterations must be a non-negative integer")
        if not (0.0 <= self.shooting_gain <= 1.0):
            raise ValueError("shooting_gain must be in [0, 1]")
        if self.cutoff_hz is not None and not (0.0 < self.cutoff_hz < 180.0):
            raise ValueError("cutoff_hz must be positive and below Nyquist (180 Hz)")
        mode_key = str(self.neural_mode).strip().lower()
        if mode_key not in _NEURAL_MODE_ALIASES:
            raise ValueError(
                f"neural_mode must be one of 'classical', 'preview', 'verified', got {self.neural_mode!r}"
            )
        object.__setattr__(self, "neural_mode", _NEURAL_MODE_ALIASES[mode_key])

    @property
    def allow_classical_fallback(self) -> bool:
        """Return whether the classical fallback is allowed."""
        return self.allow_fallback

    @property
    def document_name(self) -> str:
        """Return the name of the anthropometric model document."""
        return f"full_body_spec_anthro_{self.club}"

    @property
    def run_name(self) -> str:
        """Return the requested run name, or the capture's default name."""
        return self.output_name or f"anthro_{self.capture}"

    @property
    def document_output_dir(self) -> Path:
        """Return the directory that receives the model document."""
        from src.shared.python.motion_matching.execution import assets

        return assets.resolve_output_root(self.output_root)

    @property
    def document_path(self) -> Path:
        """Return the path of the model document."""
        return self.document_output_dir / f"{self.document_name}.json"

    @property
    def output_dir(self) -> Path:
        """Return the output directory for this run."""
        root = self.document_output_dir
        if self.output_root is not None:
            return root / self.run_name
        if root.joinpath("evidence/ground_support").is_dir() or root == FULL_BODY:
            return root / "evidence/ground_support" / self.run_name
        return root / self.run_name


__all__ = [
    "BACKENDS",
    "CAPTURES",
    "CLUBS",
    "CLUB_FOR_CAPTURE",
    "FULL_BODY",
    "IK_BACKENDS",
    "NEURAL_MODES",
    "REPO_ROOT",
    "SOLVERS",
    "STEP_MODES",
    "TRACKING_BACKENDS",
    "MatchRequest",
]
