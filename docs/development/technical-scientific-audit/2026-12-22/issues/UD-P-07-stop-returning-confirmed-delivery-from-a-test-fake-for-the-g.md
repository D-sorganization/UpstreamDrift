# UD-P-07: Stop Returning Confirmed Delivery From a Test Fake for the GSPro Destination

| Field                    | Value                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-P-07`                                                                                   |
| Severity                 | Medium                                                                                      |
| Category                 | docs-vs-code                                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                                        |
| Independent Verification | Not independently re-verified                                                               |
| Domain                   | [UD-P](../domains/UD-P.md) — Backend API, Security, Deployment, CI and Test-Suite Integrity |
| Suggested Issue Template | Bug                                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                                       |
| Size                     | M                                                                                           |
| Suggested Assignee       | Low-level agent                                                                             |
| Wave                     | 2                                                                                           |
| Depends On               | None                                                                                        |
| Related                  | None                                                                                        |
| Shares Files With        | None                                                                                        |
| Owner Decision Needed    | No                                                                                          |
| Prior Coverage           | None found.                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                              |

## Locations

- `src/api/routes/golf_simulator.py` (lines 159-168, 206-210)

## Problem

`GET /tools/golf-simulator/destinations` advertises a destination "GSPro Open Connect v1 — TCP socket connection to
GSPro Connect (port 921)" with `shot_input: supported`. Selecting it installs `FakeSimulatorAdapter`, a class whose
docstring is "Configurable fake and spy simulator adapter for unit and contract testing" and whose default receipt
state is `CONFIRMED_ACCEPTED`. Submitting a shot returns HTTP 200 with `state: "confirmed_accepted"` and
`destination_id: "gspro_tcp"` although nothing was sent anywhere. Separately, the request schema defaults every shot's
qualification to `contact="qualified"`, `numerical="converged"`, `scientific="benchmarked"`, `evidence_refs=["api"]`.

## Evidence

`src/api/routes/golf_simulator.py:159-168`:

```python
def _create_adapter(destination_id: str) -> SimulatorAdapter:
    if destination_id == "local":
        return LocalReferenceAdapter()
    if destination_id == "gspro":
        # Return FakeSimulatorAdapter or configured GSPro adapter
        return FakeSimulatorAdapter(destination_id="gspro_tcp")
    if destination_id == "fake":
        return FakeSimulatorAdapter()
    # Fallback to local
    return LocalReferenceAdapter()
```

`src/api/routes/golf_simulator.py:206-210`:

```python
class ShotQualificationSchema(BaseModel):
    contact: str = "qualified"
    numerical: str = "converged"
    scientific: str = "benchmarked"
    evidence_refs: list[str] = Field(default_factory=lambda: ["api"])
```

Reproduction — `$W/repro_gspro_fake.py` (session → prepare with `"qualification": {}` → arm → submit):

```text
advertised: GSPro Open Connect v1 | TCP socket connection to GSPro Connect (port 921) | {'state': 'supported', 'evidence': 'Open Connect v1 API'}
session: 200 {"session_id": "s1", "destination_id": "gspro", "state": "idle", "capabilities": {"shot_input": {"state": "supported", "evidence": "Fake adapter for testing"}, ...
adapter class in app.state: FakeSimulatorAdapter
prepare: 200 {"prepared_shot_id":"f967c4d0-...","shot_id":"shot-1","context_revision":1,"is_armed":false,...
arm: 200 {"prepared_shot_id":"f967c4d0-...","arm_token":"arm-cebbd6df...","state":"armed"}
submit: 200 {"shot_id":"shot-1","session_id":"s1","state":"confirmed_accepted","destination_id":"gspro_tcp",...,"detail":"Fake submission outcome: confirmed_accepted"}
```

Refutation attempts: the free-text fields do say "Fake" (`capabilities.*.evidence`, receipt `detail`), so a human
reading the raw JSON could notice. The machine-readable fields a client branches on (`state`, `destination_id`,
`is_connected`) do not. A real codec/transport exists under `src/shared/python/golf_simulator/adapters/gspro/` and is
not wired here. Any other unknown `destination_id` silently becomes the local adapter (line 167-168).

## Why It Is Wrong

A submission receipt in state `confirmed_accepted` is a statement that the external simulator accepted the shot. It
is fabricated here. Default qualification values assert numerical convergence and scientific benchmarking for data
the server has not evaluated; `AGENTS.md` ("an animation or exit code proves nothing") and the slice's provenance
requirement both demand that such labels be derived, not defaulted.

## Impact

A user or agent driving a GSPro session through the API is told shots were delivered when none were. Journals and
reports built from receipts record deliveries and qualifications that did not happen, which contaminates any later
audit of "what was sent to the simulator and with what evidence".

## Fix Specification

1. In `_create_adapter`, for `"gspro"` construct the real adapter from `adapters/gspro` using the session `config`
   (host/port). If it cannot be constructed or connected, raise `HTTPException(status_code=503)` with the reason; do
   not substitute another adapter.
2. Allow `"fake"` only when an explicit environment flag (for example `UD_GOLF_SIM_ALLOW_FAKE=1`) is set, and return
   404 otherwise. Unknown `destination_id` values must return 422, not fall back to `local`.
3. Make `/destinations` report `is_connected` and capability evidence from the adapter instance, not from literals,
   and include an `adapter_kind` field (`real` / `fake`).
4. Remove the defaults from `ShotQualificationSchema`: make the three status fields required, or default them to the
   enum members that mean "unqualified/unknown"; never default `evidence_refs` to `["api"]`.
5. Do **not** change `FakeSimulatorAdapter` itself (tests depend on it) and do not keep a "fake unless configured"
   fallback.

## Tests to Add

- `tests/unit/api/test_golf_simulator_destinations.py`: `destination_id="gspro"` with no reachable endpoint → 503 and
  no session installed; `"fake"` without the flag → 404; unknown ID → 422; a prepare request without `qualification`
  → 422 (or stored as unqualified).
- A contract test asserting no route module under `src/api/routes` imports from `adapters.fake` unless guarded by the
  flag.

## Acceptance Criteria

- [ ] `$W/repro_gspro_fake.py` no longer prints `confirmed_accepted` without a real endpoint.
- [ ] `/destinations` output is derived from adapter state.
- [ ] No shot can acquire `benchmarked`/`converged` by omission.

## Size and Dependencies

M. The real GSPro adapter's own correctness is outside this slice.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
