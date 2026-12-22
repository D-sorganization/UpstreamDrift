# UD-G-02: Reorder Velocity, Acceleration and Torque With the Coordinates on Candidate Ingestion

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-02`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | implementation-bug                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-G-03`                                                                                                            |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

I wrote one physical candidate twice from the committed `dynamics_record.npz`, once in spec order and once permuted, and ingested both. `q` came back identical; `v` and `tau` did not. The mismatch between dq/dt and `v` rose from 0.10 to 5.3 rad/s, and 40 of 41 torque labels were wrong (right hip flexion −158.9 N m was reported as −6.0). Severity is lowered because nothing in the repository triggers it today: every committed NPZ with a `coordinate_order` already matches its spec order, and no repository writer emits `coordinate_order` together with `tau`. An externally produced candidate would be corrupted silently. Fix note: the existing dynamic-profile test uses a one-column `tau` and velocity names that are not coordinate names. Raising on any width or name mismatch would break it, so actuator and velocity names need explicit handling.

## Locations

- `docs/motion_pipeline/kinetic_match.md` (lines 49-51)
- `src/shared/python/motion_matching/candidate_session.py` (lines 3-8, 346-362, 427-452, 5)
- `tests/unit/motion_matching/test_candidate_session.py` (lines 244-262)

## Problem

`ingest_candidate_session` maps a candidate from its own coordinate order to the model specification's order. It reorders the columns of `q` and then stores `v`, `a` and `tau` exactly as loaded, under the reordered names. When the two orders differ, every velocity, acceleration and torque column is attributed to the wrong joint.

## Evidence

```python
# candidate_session.py:427–437, 446–452
    target_coords = tuple(spec.get("coordinate_order", source_coords))
    ordered_q = _reorder_coordinates(q, source_coords, target_coords)
    ...
    candidate_obj = MatchedSwingCandidate(
        metadata=meta,
        time_s=time_s,
        q=ordered_q,
        v=v,
        tau=tau,
    ...
        coordinate_names=target_coords,
        time_s=time_s,
        q=ordered_q,
        v=v,
        a=a,
        tau=tau,
```

The module docstring claims the opposite: "Coordinate order remapping and tangent velocity alignment" (`candidate_session.py:5`).

Reproduction (candidate stored in order C, A, B; specification order A, B, C):

```python
"""UD-G repro: ingest_candidate_session reorders q only; v/a/tau stay in source order."""
import json, tempfile
from pathlib import Path
import numpy as np
from src.shared.python.motion_matching.candidate_session import ingest_candidate_session

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    spec_order = ["A", "B", "C"]          # canonical model order
    src_order = ["C", "A", "B"]           # order stored in the candidate NPZ
    n = 4
    t = np.linspace(0.0, 0.3, n)
    # Each column is a constant tagged by its coordinate: A=1, B=2, C=3
    tag = {"A": 1.0, "B": 2.0, "C": 3.0}
    col = np.array([tag[c] for c in src_order])
    q = np.tile(col, (n, 1))
    v = np.tile(10 * col, (n, 1))
    a = np.tile(100 * col, (n, 1))
    tau = np.tile(1000 * col, (n, 1))
    np.savez(d / "cand.npz", time_s=t, q=q, v=v, a=a, tau=tau,
             coordinate_order=np.array(src_order))
    (d / "spec.json").write_text(json.dumps({"coordinate_order": spec_order}))
    s = ingest_candidate_session(d / "cand.npz", d / "spec.json", strict=False)
    print("coordinate_names:", s.coordinate_names)
    print("q[0]  :", s.q[0], " expected [1 2 3]")
    print("v[0]  :", s.v[0], " expected [10 20 30]")
    print("a[0]  :", s.a[0], " expected [100 200 300]")
    print("tau[0]:", s.tau[0], " expected [1000 2000 3000]")
    print("joint torques by name:", s.get_joint_torques_at(0))
    print("is_accepted:", s.is_accepted, "status:", s.status, "rms_error:", s.rms_error)
    print("supports_counterfactuals:", s.supports_counterfactuals)
```

Output:

```text
coordinate_names: ('A', 'B', 'C')
q[0]  : [1. 2. 3.]  expected [1 2 3]
v[0]  : [30. 10. 20.]  expected [10 20 30]
a[0]  : [300. 100. 200.]  expected [100 200 300]
tau[0]: [3000. 1000. 2000.]  expected [1000 2000 3000]
joint torques by name: {'A': 3000.0, 'B': 1000.0, 'C': 2000.0}
is_accepted: True status: verified rms_error: 0.0
supports_counterfactuals: True
```

The existing test cannot see this. `test_ingest_candidate_session_reorders_permuted_coordinates` (`tests/unit/motion_matching/test_candidate_session.py:244–262`) asserts only the coordinate names, on a fixture whose `q` is the constant 0.1 in every column and which carries no `v` or `tau`.

Refutation attempts: checked whether `_load_npz_arrays` already reorders (it returns arrays in file order with `source_coords`); checked whether a mismatch between candidate and specification order can occur in practice (`docs/motion_pipeline/kinetic_match.md:49–51` states "The MuJoCo adapter orders coordinates differently from the bundle, and feeding bundle order scrambles every result"); checked that the counterfactual provider does not undo it (it reorders the dynamics to `session.coordinate_names`, so it trusts the labels).

## Why It Is Wrong

`q`, `v`, `a` and `tau` are all indexed by the same generalised coordinate (the model has `nq == nv`). A permutation applied to one must be applied to all. Otherwise `tau[:, i]` is the torque of joint `source[i]` shown as the torque of joint `target[i]`.

## Impact

Everything that reads a session by name is affected: `get_joint_torques_at` and the REST candidate-forces path (`src/api/services/simulation_service.py:1104`), the capability route (`src/api/routes/capabilities.py:123`), the tour matching viewer (`src/tools/tour_matching_viewer/gui.py:500`) and the counterfactual rollouts, which take the initial velocity from `session.v` and the baseline loads from `session.tau` (`counterfactual.py:532–560`). A counterfactual then starts from a state whose positions and velocities belong to different joints. The hip torque is displayed on the knee with no warning.

## Fix Specification

1. In `candidate_session.py`, replace `_reorder_coordinates` with a function that computes the column index list once and returns it: `col_indices = [source_coords.index(c) for c in target_coords]`, with the existing set-equality check.
2. Apply `col_indices` to `q`, and to each of `v`, `a` and `tau` that is not `None`. Mark each result read-only, as `ordered_q` is now.
3. Before indexing, check that each present array has `shape[1] == len(source_coords)`. If `tau` has a different width (an actuator-only table), do not guess: raise `ValueError` naming the array, its width and the expected width. The metadata carries `velocity_names` and `actuator_names`; if those differ from `coordinate_names`, reorder `v` by `velocity_names` and `tau` by `actuator_names` against the specification, and raise if a required name is missing.
4. Update `meta` so that `coordinate_names`, `velocity_names` and `actuator_names` on the stored `MatchedSwingCandidate` describe the reordered arrays. Today the candidate object keeps the source-order metadata next to a target-order `q`.
5. `external_forces` are not per-coordinate; leave them alone.
6. Do **not** silently skip the reorder when shapes disagree, and do not fix this in the callers.

## Tests to Add

- In `tests/unit/motion_matching/test_candidate_session.py`: a dynamic candidate with three coordinates in order C, A, B and column-distinct values (`q` columns 3, 1, 2; `v` 30, 10, 20; `a` 300, 100, 200; `tau` 3000, 1000, 2000); specification order A, B, C. Assert `session.q[0] == [1, 2, 3]`, `session.v[0] == [10, 20, 30]`, `session.a[0] == [100, 200, 300]`, `session.tau[0] == [1000, 2000, 3000]`, and that `get_joint_torques_at` returns `{"A": 1000, "B": 2000, "C": 3000}`.
- Change the existing permutation test's fixture so its `q` columns are distinct and assert the values.
- A test that a `tau` whose width differs from the coordinate count raises `ValueError`.

## Acceptance Criteria

- [ ] `repro_E_candidate_session_reorder.py` prints the expected values on every line.
- [ ] The stored candidate's metadata names match its array columns.
- [ ] The new tests fail on the current code and pass after the change.

## Size and Dependencies

S. No dependencies.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
