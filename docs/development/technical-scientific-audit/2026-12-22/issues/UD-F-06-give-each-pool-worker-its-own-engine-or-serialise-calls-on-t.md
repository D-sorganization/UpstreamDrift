# UD-F-06: Give Each Pool Worker Its Own Engine or Serialise Calls on the Shared One

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-06`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | architecture                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | M                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 2                                                                               |
| Depends On               | `UD-F-03`                                                                       |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-03`, `UD-F-05`, `UD-F-07`                                                 |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | referenced in code as issue #4008                                               |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/simscape/_cache.py` (lines 11)
- `src/engines/simscape/_engine_pool.py`
- `src/engines/simscape/_pool_worker.py` (lines 61-76)
- `src/engines/simscape/adapter.py` (lines 196-199, 197-199)
- `src/engines/simscape/pool.py` (lines 1-8, 3-8)

## Problem

`SimscapeAdapterPool` documents one MATLAB engine per worker and true parallelism. Every worker builds a
`SimscapeAdapter`, and every adapter takes the process-wide singleton from `get_shared_engine`. So a pool
of N has one engine, N threads call `sim` on it at once with no lock, and each worker's `close()` issues
`close_system` on the model the others are still using. `_cache.py` says the adapter "serialises all MATLAB
Engine calls behind its own lock"; there is no lock in `adapter.py`.

## Evidence

`src/engines/simscape/pool.py:3-8`:

```python
This module implements :class:`SimscapeAdapterPool`, the multi-engine
extension of the singleton MATLAB engine that ``_engine_pool.py``
provides for issue #4007. Each worker thread owns its own adapter and
its own MATLAB Engine, so N candidate-fit simulations can run truly in
parallel — the MATLAB Engine API for Python releases the GIL while a
``sim()`` is in flight.
```

`adapter.py:197-199` says the opposite: "every adapter in the same process shares the singleton, and the
adapter itself does not run MATLAB calls in parallel."

Reproduction (`../evidence/UD-F/repro_adapter2.py.txt` F; the fake keeps the real one-engine-per-process semantics):

```
F. SimscapeAdapterPool: number of distinct MATLAB engines for pool_size=4
  batch of 8 completed: 8
  workers with adapters: 4 | distinct engine objects: 1 | engines started: 1
  threads that called sim on the ONE engine: 4 | max concurrent sim() calls into that engine: 4
  close_system calls issued on the shared engine at pool close: 4
```

## Why It Is Wrong

One MATLAB session has one base workspace and one loaded copy of the model. Concurrent calls that set
model-workspace variables and run `sim` on the same model can interleave parameter writes between
candidates, so a result may belong to another worker's coefficients. At best MATLAB queues the calls and
the pool gives no speed-up.

## Impact

Batch fits through the pool can return results computed with another candidate's coefficients, or no
parallel gain. Not observable without MATLAB, hence Medium rather than High.

## Fix Specification

1. In `_pool_worker.py`, start a dedicated engine per worker (`matlab.engine.start_matlab()` via a new
   `_engine_pool.start_private_engine()`), pass it to the adapter through a new constructor argument
   `engine=`, and quit it in `_PoolWorker.close()`.
2. In `SimscapeAdapter.close()`, call `close_system` only when the adapter owns its engine.
3. If per-worker engines are not wanted yet, add a module-level `threading.Lock` in `_engine_pool.py`,
   take it around every engine call in the adapter, and rewrite the `pool.py` docstring to say execution
   is serialised.
4. Correct the `_cache.py` docstring to match whichever option is implemented.

## Tests to Add

- Fake-engine test: `pool_size=4` → 4 distinct engine objects (option 1) or max concurrent calls == 1 (option 3).
- Test that closing one worker does not call `close_system` on an engine another worker uses.

## Acceptance Criteria

- [ ] Docstrings in `pool.py`, `adapter.py`, `_cache.py` describe the same concurrency model.
- [ ] No engine object receives overlapping `sim` calls from two threads.

## Size and Dependencies

M. After UD-F-03.

## Reproduction Scripts

- [`repro_adapter2.py.txt`](../evidence/UD-F/repro_adapter2.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
