"""Native-timing body motion bound to one flexible-shaft model (#17860)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.club_shaft_chain import passive_coordinates
from src.shared.python.swing_comparison.variation import (
    SwingSample,
    SwingVariationBundle,
    ValidityStatus,
    normalized_phase,
)

Array = NDArray[np.float64]
Club = Literal["driver", "7iron"]
Source = Literal["fixture", "measured"]
CLUB_KEYS: dict[Club, str] = {"driver": "driver", "7iron": "iron7"}


def shaft_model_id(spec_bytes: bytes) -> str:
    """Name the shaft by a digest of its springs, damping and section record."""
    spec = json.loads(spec_bytes)
    names = set(passive_coordinates(spec))
    if not names:
        raise ValueError("A rigid shaft has no flexible model ID")
    springs = [
        p
        for joint in spec["joints"]
        for p in joint["primitives"]
        if p.get("coordinate") in names
    ]
    record = json.dumps([spec["club"], springs], sort_keys=True)
    digest = hashlib.sha256(record.encode()).hexdigest()
    return f"chain-{spec['club']['name']}-{digest[:12]}"


@dataclass(frozen=True, eq=False)
class FlexibleBaseline:
    """Closed-grip body samples in model order, without solved shaft states."""

    baseline_id: str
    club: Club
    source: Source
    spec_bytes: bytes
    time_s: Array
    body_q: Array
    top: int
    impact: int

    def __post_init__(self) -> None:
        if self.club not in CLUB_KEYS or self.source not in ("fixture", "measured"):
            raise ValueError("Expected a known club and source")
        club = json.loads(self.spec_bytes)["club"]["name"]
        if club != CLUB_KEYS[self.club]:
            raise ValueError(f"The model carries a {club}, not a {self.club}")
        shaft_model_id(self.spec_bytes)
        self.preview()

    @property
    def shaft_model_id(self) -> str:
        return shaft_model_id(self.spec_bytes)

    def content_sha256(self) -> str:
        """Bind the model bytes and every body sample."""
        digest = hashlib.sha256(self.spec_bytes)
        digest.update(self.preview().content_sha256().encode())
        return digest.hexdigest()

    def preview(self) -> SwingVariationBundle:
        """Express the motion as a validated v1 kinematic preview."""
        times = tuple(float(t) for t in self.time_s)
        phase = normalized_phase(times, top_index=self.top, impact_index=self.impact)
        return SwingVariationBundle(
            schema_version="1.0",
            bundle_id=self.baseline_id,
            baseline_id=self.baseline_id,
            shaft_model="flexible",
            shaft_model_id=self.shaft_model_id,
            spec_hash=hashlib.sha256(self.spec_bytes).hexdigest(),
            source=self.source,
            validity=ValidityStatus.KINEMATIC_PREVIEW_ONLY,
            arc_length_scale=1.0,
            achieved_chs_mph=None,
            failure_reason=None,
            samples=tuple(
                SwingSample(
                    time_s=t, phase=p, body_q=tuple(q), shaft_q=None, loads=None
                )
                for t, p, q in zip(times, phase, self.body_q.tolist(), strict=True)
            ),
            top_index=self.top,
            impact_index=self.impact,
        )

    def save(self, path: Path) -> None:
        """Write a pickle-free archive for the solver process."""
        np.savez_compressed(
            path,
            identity=np.array([self.baseline_id, self.club, self.source]),
            spec=np.frombuffer(self.spec_bytes, dtype=np.uint8),
            time_s=self.time_s,
            body_q=self.body_q,
            events=np.array([self.top, self.impact]),
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        with np.load(path, allow_pickle=False) as data:
            name, club, source = (str(x) for x in data["identity"])
            top, impact = (int(x) for x in data["events"])
            return cls(
                name,
                club,  # type: ignore[arg-type]
                source,  # type: ignore[arg-type]
                data["spec"].tobytes(),
                data["time_s"],
                data["body_q"],
                top,
                impact,
            )
