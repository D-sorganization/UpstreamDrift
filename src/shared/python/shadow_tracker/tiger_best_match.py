"""Deterministic best-match selection among Tiger 2000 scorecards (#15837).

Pillar 1 compares candidates (e.g. A_only, B_only, fused_AB) that were each
already evaluated by ``markerless_scorecard`` against one identical referee
set. Selection never upgrades a verdict: a below_gate winner stays
below_gate, and the unverified timebase / image-only qualification fields are
carried through unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Final, Literal

from . import _validation as _v
from .markerless_scorecard import (
    MarkerlessScorecard,
    ScorecardGates,
    load_scorecard_gates,
)

BEST_MATCH_SCHEMA_VERSION: Final[str] = "tiger-best-match/1.0.0"

_CLASS_RANK: Final[dict[str, int]] = {
    "kinematic_3d_plausible": 0,
    "kinematic_2d_match": 1,
    "below_gate": 2,
}


def _finite_metric(scorecard: MarkerlessScorecard, key: str) -> float:
    """Return a finite, non-negative metric or fail closed as unrankable."""
    value = scorecard.metrics.get(key)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"unrankable candidate {scorecard.candidate_id!r}: {key} missing"
        )
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(
            f"unrankable candidate {scorecard.candidate_id!r}: {key} not finite/non-negative"
        )
    return number


def normalized_match_cost(
    scorecard: MarkerlessScorecard, gates: ScorecardGates
) -> float:
    """Gate-normalized joint cost: sqrt((kp/ceiling)^2 + (shaft/ceiling)^2).

    Preconditions: ``kp_px`` and ``ang_deg`` metrics are finite and >= 0.
    """
    kp = _finite_metric(scorecard, "kp_px") / gates.ceiling("keypoint_rmse_px")
    ang = _finite_metric(scorecard, "ang_deg") / gates.ceiling("shaft_angle_deg")
    return math.hypot(kp, ang)


def _rank_key(scorecard: MarkerlessScorecard, gates: ScorecardGates) -> tuple:
    """Deterministic ordering: verdict, class, cost, failures, then id."""
    return (
        0 if scorecard.status == "passed" else 1,
        _CLASS_RANK[scorecard.match_classification],
        normalized_match_cost(scorecard, gates),
        len(scorecard.failing_phases),
        len(scorecard.failure_reasons),
        scorecard.candidate_id,
    )


def rank_best_matches(
    scorecards: list[MarkerlessScorecard] | tuple[MarkerlessScorecard, ...],
    gates: ScorecardGates | None = None,
) -> tuple[MarkerlessScorecard, ...]:
    """Rank scorecards best-first under fail-closed comparability contracts.

    Preconditions: non-empty input, unique candidate ids, one shared
    pinned_reference and heldout_set_sha256, gates pin matches, and every
    candidate has finite kp_px/ang_deg metrics.
    Postconditions: input order does not affect the ranking.
    """
    if not scorecards:
        raise ValueError("scorecards must be non-empty")
    g = gates or load_scorecard_gates()
    ids = [s.candidate_id for s in scorecards]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate candidate_id in scorecards")
    pins = {json.dumps(s.pinned_reference, sort_keys=True) for s in scorecards}
    gate_pin = json.dumps(g.pinned_reference, sort_keys=True)
    if len(pins) != 1 or pins != {gate_pin}:
        raise ValueError("scorecard pinned_reference mismatch against gates")
    if len({s.heldout_set_sha256 for s in scorecards}) != 1:
        raise ValueError(
            "heldout_set_sha256 mismatch: scorecards use different referees"
        )
    for scorecard in scorecards:  # fail closed before any ordering is exposed
        _finite_metric(scorecard, "kp_px")
        _finite_metric(scorecard, "ang_deg")
    return tuple(sorted(scorecards, key=lambda s: _rank_key(s, g)))


@dataclass(frozen=True, slots=True)
class TigerBestMatchResult:
    """Immutable best-match receipt naming the winning scorecard verbatim."""

    schema_version: str
    winner_candidate_id: str
    winner_content_sha256: str
    winner_status: str
    winner_classification: str
    ranked_candidate_ids: tuple[str, ...]
    heldout_set_sha256: str
    timebase: Literal["unverified"] = "unverified"
    physical_time_verified: Literal[False] = False
    qualification: Literal["image_observations_only"] = "image_observations_only"
    content_sha256: str = ""

    def __post_init__(self) -> None:
        """Validate schema/id/timebase invariants and compute content hash."""
        _v.check_schema_version(self.schema_version, BEST_MATCH_SCHEMA_VERSION)
        _v.check_id(self.winner_candidate_id, "winner_candidate_id")
        if self.timebase != "unverified" or self.physical_time_verified is not False:
            raise ValueError("Best-match timebase must remain unverified")
        if self.qualification != "image_observations_only":
            raise ValueError("qualification must remain 'image_observations_only'")
        if (
            not self.ranked_candidate_ids
            or self.ranked_candidate_ids[0] != self.winner_candidate_id
        ):
            raise ValueError("ranked_candidate_ids must start with the winner")
        payload = {k: v for k, v in asdict(self).items() if k != "content_sha256"}
        raw = json.dumps(
            payload, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if not self.content_sha256:
            object.__setattr__(self, "content_sha256", digest)
        elif self.content_sha256 != digest:
            raise ValueError("content_sha256 mismatch")

    @property
    def is_passed(self) -> bool:
        """Return True iff the winning scorecard itself passed its gates."""
        return self.winner_status == "passed"


def select_best_match(
    scorecards: list[MarkerlessScorecard] | tuple[MarkerlessScorecard, ...],
    gates: ScorecardGates | None = None,
) -> TigerBestMatchResult:
    """Select the best-ranked scorecard and emit a hash-pinned receipt."""
    ranked = rank_best_matches(scorecards, gates)
    winner = ranked[0]
    return TigerBestMatchResult(
        schema_version=BEST_MATCH_SCHEMA_VERSION,
        winner_candidate_id=winner.candidate_id,
        winner_content_sha256=winner.content_sha256,
        winner_status=winner.status,
        winner_classification=winner.match_classification,
        ranked_candidate_ids=tuple(s.candidate_id for s in ranked),
        heldout_set_sha256=winner.heldout_set_sha256,
    )
