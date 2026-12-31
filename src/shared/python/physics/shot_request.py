"""Shared Desktop and Web replay request for Shot Lab (#18169)."""

import json
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.prediction_validation.vocabulary import unique_keys

from .shot_lab import Delivery, Scenario, deliver
from .shot_sampling import Spreads, sample

_MAX_SAFE_INTEGER = 2**53 - 1


class ShotRequest(BaseModel):
    """One immutable setup, both noise sources and their replay controls."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )

    schema_version: Literal["1.0"]
    scenario: Scenario
    spreads: Spreads
    seed: int = Field(ge=-_MAX_SAFE_INTEGER, le=_MAX_SAFE_INTEGER)
    count: int = Field(ge=1, le=10_000)
    setup: bool
    residual: bool

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Load a client request without silently accepting repeated fields."""
        # Strict JSON mode constructs the two dataclasses from JSON objects.
        # Check duplicates first, before the decoder collapses repeated keys.
        json.loads(text, object_pairs_hook=unique_keys)
        return cls.model_validate_json(text)

    def attempts(self) -> list[Scenario]:
        """Replay a fresh ordered batch without changing either source's draws."""
        return sample(
            self.scenario,
            self.spreads,
            seed=self.seed,
            count=self.count,
            setup=self.setup,
            residual=self.residual,
        )

    def deliveries(self) -> list[Delivery]:
        """Return one delivery per attempt, including ground contacts and misses."""
        return [deliver(shot) for shot in self.attempts()]
