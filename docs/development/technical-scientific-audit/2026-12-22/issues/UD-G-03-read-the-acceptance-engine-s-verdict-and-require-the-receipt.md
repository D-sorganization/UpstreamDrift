# UD-G-03: Read the Acceptance Engine's Verdict and Require the Receipt Hashes on Ingestion

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-03`                                                                                                            |
| Severity                 | High                                                                                                                 |
| Category                 | implementation-bug                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 1                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | `UD-G-02`                                                                                                            |
| Shares Files With        | `UD-G-02`, `UD-G-10`, `UD-H-02`, `UD-H-14`, `UD-H-17`                                                                |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

None of the 24 committed receipts with an acceptance block contains the key the code reads (`is_accepted`); all use `is_physically_accepted`. The parser returned accepted for all 20 under `docs/`, although every one says `is_physically_accepted: false`. I also ingested six committed Pinocchio candidates in strict mode with matching specs. Their receipts have no acceptance block, and all six came back accepted, `verified`, with 0.0 marker error; the repository's own `matched_swing_ledger.json` lists five of them as REJECTED. `GET /capabilities/candidate_session` publishes these values. Correction: those six store `u`, not `tau`, so counterfactuals stay disabled for them. The "counterfactuals on a rejected fit" consequence needs a candidate file no repository writer produces. This is separate from UD-H-02: different file, different key, separate fix.

## Locations

- `docs/development/full_body_models/evidence/mjx_benchmark/driver_shooting/receipt.json`
- `src/shared/python/motion_matching/acceptance.py` (lines 145-158)
- `src/shared/python/motion_matching/candidate_session.py` (lines 116-124, 272-290, 276-277, 364-373, 93-100)
- `src/shared/python/motion_matching/pipeline/receipt.py` (lines 218-219, 219)
- `src/shared/python/motion_matching/surrogate/p3_dataset_export_benchmark_16159.py`
- `src/shared/python/shadow_tracker/contracts.py`
- `tests/unit/motion_matching/test_candidate_session.py` (lines 118-124)

## Problem

Candidate ingestion decides whether a fit is accepted by reading `acceptance.is_accepted` from the receipt and defaulting to `True` when the key is absent. The repository's acceptance engine never writes that key. It writes `is_physically_accepted`. So every receipt produced by the pipeline is ingested as accepted, including rejected ones, and a rejected dynamic candidate is offered for counterfactual rollouts. Two further defaults point the same way: a receipt that carries no hashes passes the "cryptographic integrity" check, and `rms_error` reports 0.0 when the receipt has no marker error.

## Evidence

```python
# candidate_session.py:369–372
    acc = receipt_data.get("acceptance", {}) if receipt_data else {}
    is_accepted = bool(acc.get("is_accepted", True))
    status = str(acc.get("status", "verified" if is_accepted else "rejected"))
    reason = str(acc.get("reason", ""))
```

What the acceptance engine writes (`acceptance.py:154–158`, attached to receipts at `pipeline/receipt.py:219`):

```python
        return {
            "horizon": self.horizon.value,
            "is_physically_accepted": self.is_physically_accepted,
            "status": self.status,
            "gates": [g.as_dict() for g in self.gates],
```

A survey of the committed receipts under `docs/`: 20 carry an `acceptance` block; all 20 have `is_physically_accepted` and none has `is_accepted`; 18 have status `REJECTED`, 1 `PASSED`, 1 `DIAGNOSTIC`.

The hash check is conditional on the receipt offering a hash (`candidate_session.py:276–277`): `cand_expected = receipt_data.get("candidate_sha256")` then `if cand_expected and cand_expected != candidate_sha256:`.

Reproduction, using the acceptance block of the committed receipt `docs/development/full_body_models/evidence/mjx_benchmark/driver_shooting/receipt.json` verbatim, in strict mode (the default):

```python
"""UD-G repro G: a committed REJECTED acceptance receipt is ingested as accepted."""
import json, tempfile, hashlib
from pathlib import Path
import numpy as np
from src.shared.python.motion_matching.candidate_session import ingest_candidate_session, _parse_acceptance

real = json.loads(Path("<checkouts>/UpstreamDrift/docs/development/full_body_models/evidence/"
                       "mjx_benchmark/driver_shooting/receipt.json").read_text())
acc = real["acceptance"]
print("committed receipt acceptance: status =", acc["status"], "| is_physically_accepted =", acc["is_physically_accepted"],
      "| failed gates:", [g["name"] for g in acc["gates"] if g["status"] == "failed"])
print("_parse_acceptance ->", _parse_acceptance(real)[:3])

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    names = ["A", "B"]
    t = np.linspace(0, 0.1, 5)
    meta = {"schema_version": "matched-swing-candidate-v1", "profile": "dynamic", "engine": "mujoco",
            "model_name": "m", "model_sha256": "", "coordinate_names": names, "velocity_names": names,
            "actuator_names": names}
    np.savez(d / "cand.npz", time_s=t, q=np.zeros((5, 2)), v=np.zeros((5, 2)), tau=np.zeros((5, 2)),
             coordinate_order=np.array(names), metadata_json=json.dumps(meta))
    (d / "spec.json").write_text(json.dumps({"coordinate_order": names}))
    (d / "receipt.json").write_text(json.dumps({"acceptance": acc}))     # the committed REJECTED block, verbatim
    try:
        s = ingest_candidate_session(d / "cand.npz", d / "spec.json", d / "receipt.json")   # strict=True default
        print("session.is_accepted:", s.is_accepted, "| status:", s.status, "| supports_counterfactuals:", s.supports_counterfactuals)
    except Exception as e:
        print("ingest raised:", type(e).__name__, e)
    (d / "receipt.json").write_text(json.dumps({"note": "no acceptance block at all"}))
    try:
        s = ingest_candidate_session(d / "cand.npz", d / "spec.json", d / "receipt.json")
        print("no acceptance block -> is_accepted:", s.is_accepted, "| status:", s.status, "| rms_error:", s.rms_error,
              "| supports_counterfactuals:", s.supports_counterfactuals)
    except Exception as e:
        print("ingest raised:", type(e).__name__, e)
```

Output:

```text
committed receipt acceptance: status = REJECTED | is_physically_accepted = False | failed gates: ['whole_marker_rmse_m', 'max_normal_force_n', 'weight_fraction']
_parse_acceptance -> (True, 'REJECTED', '')
session.is_accepted: True | status: REJECTED | supports_counterfactuals: True
no acceptance block -> is_accepted: True | status: verified | rms_error: 0.0 | supports_counterfactuals: True
```

The test fixture hides the mismatch: `_create_receipt` in `tests/unit/motion_matching/test_candidate_session.py:118–124` writes a hand-made block with `"is_accepted"`, a shape no production writer emits.

Refutation attempts: searched `src/` for any writer of `"is_accepted"` inside an `acceptance` block (none; the only writers of that key are unrelated row dictionaries in `surrogate/p3_dataset_export_benchmark_16159.py`, `shadow_tracker/contracts.py` and the counterfactual fork payload); checked how sibling consumers read the block (`ledger.py:398–404` requires gate results and otherwise marks the receipt unverified, which is the fail-closed behaviour ingestion lacks).

## Why It Is Wrong

The module's own contract is "Conspicuous rejected fit inspection" and "never fabricated" values (`candidate_session.py:6–7`). A default of accepted on a missing or misnamed key inverts that. A marker error of 0.0 is a perfect fit, not an unknown one. An integrity check that passes when the receipt omits the hash binds nothing.

## Impact

On the default path, `session.is_accepted` is `True` and `supports_counterfactuals` is `True` for a fit that failed three physical gates (marker RMSE 84 mm against a 60 mm limit, missing contact forces, weight fraction out of range). The capability route publishes `is_accepted` to clients (`src/api/routes/capabilities.py:143`). A user can run and compare counterfactuals on a rejected fit that the interface reports as accepted.

## Fix Specification

1. In `candidate_session.py::_parse_acceptance`:
   1. If the receipt is `None` or has no `acceptance` mapping, return `is_accepted=False`, `status="unverified"`, `reason="receipt carries no acceptance block"`.
   2. Read `is_physically_accepted` first. Accept the legacy key `is_accepted` only if `is_physically_accepted` is absent. If neither key is present, return not accepted with status `"unverified"`.
   3. Require the value to be a real `bool`; anything else is not accepted, with a reason.
   4. If a `status` string is present and is one of `REJECTED`, `rejected`, `FAILED`, force `is_accepted=False` regardless of the flag, and log a warning if the two disagree.
2. Change `rms_error` to return `float | None` and return `None` when the receipt has no `shared_metrics.whole_marker_rmse_m`. Update its callers (search `rms_error` under `src/`) to render "unknown" for `None`. Do not substitute NaN silently in a JSON payload; emit `null`.
3. In `_validate_receipt_hashes`, when `strict=True`, raise `ValueError` if the receipt lacks `candidate_sha256`, or lacks both the document hash keys it currently accepts. Thread the `strict` flag into the function. With `strict=False`, keep the current behaviour but record `hash_bound: False` on the session.
4. Add a `hash_bound: bool` and an `acceptance_source: str` field (`"is_physically_accepted"`, `"is_accepted"` or `"none"`) to `CandidateSession`, and include both in the capability payload.
5. Do **not** make the committed REJECTED receipts pass by editing them, and do not keep `True` as any default.

## Tests to Add

- Parametrised over every committed `receipt*.json` under `docs/` that has an `acceptance` block: `_parse_acceptance(receipt)[0]` equals `receipt["acceptance"]["is_physically_accepted"]`.
- Strict ingestion with a receipt lacking `candidate_sha256` raises `ValueError`.
- A receipt with no `acceptance` block yields `is_accepted is False`, `status == "unverified"`, `supports_counterfactuals is False`, `rms_error is None`.
- Change `_create_receipt` in the existing test module to emit the acceptance engine's real shape (call `AcceptanceVerdict(...).as_dict()`), and keep one legacy-shape case.

## Acceptance Criteria

- [ ] `repro_G_rejected_receipt_accepted.py` prints `session.is_accepted: False` and `supports_counterfactuals: False` for the committed REJECTED block.
- [ ] No default in `candidate_session.py` evaluates to accepted, verified or zero error.
- [ ] Strict ingestion refuses a receipt without hashes.
- [ ] The REST capability payload distinguishes unknown from zero marker error.

## Size and Dependencies

S to M (the `rms_error` type change touches API and viewer callers). Independent of UD-G-02 but in the same file; one pull request each is fine.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
