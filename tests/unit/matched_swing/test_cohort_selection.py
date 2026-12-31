"""Synthetic MultiSenseGolf cohort contracts (#18024)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.shared.python.matched_swing.cohort_selection import (
    CohortTrial,
    persist_cohort,
    select_cohort,
)
from src.shared.python.matched_swing.partition_isolation import (
    PartitionIsolationError,
    build_partition_scope,
)
from src.shared.python.motion_datasets.matched_manifest import MatchedSwingManifest
from src.shared.python.motion_datasets.multisense_contract import MultiSenseEventsV1

pytestmark = pytest.mark.unit

BASE = CohortTrial(
    golfer_id="P17",
    trial_id="T1",
    events=MultiSenseEventsV1(0.1, 0.5, 1.0),
    first_sample_s=0.1,
    last_sample_s=1.0,
    wrists_clean=True,
    club_speed_mps=40.0,
    launch_scalars=(56.0, 0.3, -0.1),
)


def _matched(
    trial: CohortTrial,
    *,
    overlay: bool = False,
    round_trip: bool = True,
    dataset: str = "MultiSenseGolf",
) -> CohortTrial:
    manifest = MatchedSwingManifest.model_validate_json(
        json.dumps(
            {
                "schema_version": "matched_swing_v1",
                "golfer_id": trial.golfer_id,
                "trial_id": trial.trial_id,
                "club": "iron",
                "club_observability": "ESTIMATED",
                "sources": [{"dataset": dataset, "sha256": "a" * 64}],
                "c3d": {"sha256": "b" * 64, "point_rate_hz": 96},
                "insole": {"sha256": "c" * 64, "rate_hz": 10, "timestamps": "native"},
                "trajectory": {
                    "sha256": "d" * 64,
                    "schema_version": "canonical_swing_v1",
                    "units": "SI",
                    "up_axis": "Z",
                },
                "mujoco_ik_sha256": "e" * 64,
                "mujoco_fd_sha256": None,
                "tools": [{"name": "synthetic", "version": "1"}],
                "receipts": [
                    {"gate": "body_ik", "passed": True, "sha256": "1" * 64},
                    {
                        "gate": "c3d_round_trip",
                        "passed": round_trip,
                        "sha256": "2" * 64,
                    },
                    {"gate": "club_overlay", "passed": overlay, "sha256": "3" * 64},
                ],
                "showcase_eligible": round_trip,
            }
        )
    )
    return replace(trial, manifest=manifest)


@pytest.mark.parametrize(
    "trial,reason",
    [
        (replace(BASE, events=None), "incomplete_window"),
        (replace(BASE, first_sample_s=0.11), "incomplete_window"),
        (replace(BASE, last_sample_s=0.99), "incomplete_window"),
        (replace(BASE, first_sample_s=float("-inf")), "incomplete_window"),
        (replace(BASE, wrists_clean=False), "unclean_wrists"),
        (replace(BASE, wrists_clean=None), "unclean_wrists"),
        (replace(BASE, launch_scalars=()), "invalid_launch"),
        (replace(BASE, launch_scalars=(0.1, float("inf"))), "invalid_launch"),
        (replace(BASE, launch_scalars=(True,)), "invalid_launch"),
        (replace(BASE, club_speed_mps=float("nan")), "invalid_club_speed"),
        (replace(BASE, club_speed_mps=10**400), "invalid_club_speed"),
        (replace(BASE, club_speed_mps=0), "invalid_club_speed"),
    ],
)
def test_ineligible_trials_have_receipts_but_no_rank(
    trial: CohortTrial, reason: str
) -> None:
    result = select_cohort([trial])
    assert not result.selected
    assert result.receipts[0].reasons == (reason,)
    assert result.receipts[0].rank is None
    assert result.coverage.completed_trials == 0


def test_ranking_is_stable_per_golfer_and_excludes_rejections() -> None:
    trials = [
        replace(BASE, trial_id="T3", club_speed_mps=40.1),
        replace(BASE, trial_id="T2", club_speed_mps=40.2),
        replace(BASE, trial_id="T4", club_speed_mps=90.0, wrists_clean=False),
        replace(BASE, golfer_id="P18", club_speed_mps=15.0),
    ]
    result = select_cohort(trials)
    assert result == select_cohort(reversed(trials))
    assert [(r.golfer_id, r.trial_id) for r in result.selected] == [
        ("P17", "T2"),
        ("P18", "T1"),
    ]
    assert [r.rank for r in result.receipts] == [1, 2, None, 1]
    assert result.selected[0].median_speed_mps == pytest.approx(40.15)
    assert result.coverage.body_golfers == 0
    odd = select_cohort([*trials, BASE])
    assert odd.selected[0].trial_id == "T3"


def test_persistence_round_trips_reasons_and_selection(tmp_path: Path) -> None:
    scope = build_partition_scope("MultiSenseGolf", tmp_path)
    bad = replace(BASE, trial_id="T2", club_speed_mps=float("nan"), wrists_clean=False)
    path = persist_cohort(scope, [bad, BASE])
    assert path.is_relative_to(scope.store_root)
    data = path.read_bytes()
    stored = json.loads(data)
    assert stored["schema_version"] == "matched_swing_cohort_v1"
    assert stored["selected"][0]["trial_id"] == "T1"
    assert stored["receipts"][1]["reasons"] == ["invalid_club_speed", "unclean_wrists"]
    assert b"NaN" not in data
    assert persist_cohort(scope, [BASE, bad]).read_bytes() == data
    with pytest.raises(ValueError, match="duplicate"):
        persist_cohort(scope, [BASE, BASE])
    with pytest.raises(ValueError, match="empty"):
        persist_cohort(scope, [])
    assert path.read_bytes() == data


def test_eight_body_matches_are_not_full_batch_or_overlay_coverage() -> None:
    trials = [
        _matched(replace(BASE, golfer_id=f"P{i}"), overlay=i == 17)
        for i in range(17, 25)
    ]
    trials.extend(
        [_matched(replace(BASE, trial_id="T2")), replace(BASE, trial_id="T3")]
    )
    counts = select_cohort(trials).coverage
    assert counts.body_golfers == counts.golfer_target == 8
    assert counts.overlay_golfers == 1
    assert counts.completed_trials == 9
    assert counts.trial_target == 833


def test_mismatched_evidence_and_invalid_identities_fail_closed(tmp_path: Path) -> None:
    for trial in (
        replace(BASE, golfer_id="P16"),
        replace(BASE, trial_id=" "),
        replace(_matched(BASE), trial_id="T2"),
        _matched(BASE, dataset="GolfPose"),
    ):
        with pytest.raises(ValueError):
            select_cohort([trial])
    with pytest.raises(PartitionIsolationError):
        persist_cohort(build_partition_scope("GolfPose", tmp_path), [BASE])


def test_failed_round_trip_keeps_fit_evidence_and_allows_an_alternative(
    tmp_path: Path,
) -> None:
    failed = _matched(BASE, overlay=True, round_trip=False)
    alternate = replace(BASE, trial_id="T2")
    scope = build_partition_scope("MultiSenseGolf", tmp_path)
    snapshot = json.loads(persist_cohort(scope, [failed, alternate]).read_bytes())
    assert snapshot["selected"][0]["trial_id"] == "T2"
    rejected = snapshot["receipts"][0]
    assert rejected["reasons"] == ["failed_c3d_round_trip"]
    assert rejected["gate_digests"]["c3d_round_trip"] == "2" * 64
    assert not rejected["overlay_eligible"]
    assert snapshot["coverage"]["completed_trials"] == 0


def test_full_target_counts_unique_trials_even_when_speeds_tie() -> None:
    trials = (
        _matched(replace(BASE, golfer_id=f"P{17 + i % 8}", trial_id=f"T{i}"))
        for i in range(833)
    )
    result = select_cohort(trials)
    assert len(result.selected) == 8
    assert result.coverage.completed_trials == result.coverage.trial_target
    assert result.coverage.overlay_golfers == 0


def test_qualified_multisense_source_matches_manifest_policy() -> None:
    trial = _matched(BASE, dataset="MultiSenseGolf/session")
    assert select_cohort([trial]).coverage.body_golfers == 1


def test_failed_promotion_preserves_prior_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = build_partition_scope("MultiSenseGolf", tmp_path)
    path = persist_cohort(scope, [BASE])
    previous = path.read_bytes()

    def fail_replace(*args: object) -> None:
        raise OSError("synthetic disk failure")

    monkeypatch.setattr("os.replace", fail_replace)
    with pytest.raises(OSError):
        persist_cohort(scope, [replace(BASE, trial_id="T2")])
    assert path.read_bytes() == previous
    assert list(path.parent.iterdir()) == [path]
