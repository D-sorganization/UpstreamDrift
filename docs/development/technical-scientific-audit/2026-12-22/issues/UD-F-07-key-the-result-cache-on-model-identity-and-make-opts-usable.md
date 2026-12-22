# UD-F-07: Key the Result Cache on Model Identity and Make `opts` Usable

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-07`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | implementation-bug                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 2                                                                               |
| Depends On               | `UD-F-03`                                                                       |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-03`, `UD-F-05`, `UD-F-06`                                                 |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | referenced in code as issue #4008                                               |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/simulate_with_coefficients.m` (lines 240, 260)
- `src/engines/simscape/adapter.py` (lines 1024-1029, 942-944, 942-950)

## Problem

Four defects in the cached simulate path:

1. The key contains the model _name_ (file stem) but not its path or content, and `load_from_path` does not
   clear the cache. After loading a different `.slx` with the same stem, the adapter returns the first
   model's result.
2. Passing the documented `opts=` keyword raises `PreconditionError`, because the precondition lambda only
   accepts `(self, coeffs)`.
3. `opts` is hashed into the key and documented as "forwarded to the MATLAB helper", but
   `_simulate_uncached` ignores it.
4. `matlab_version` is part of the key but is `""` whenever the engine is started lazily in
   `_simulate_uncached` rather than in `_load_matlab_model`.

On the MATLAB side the cache key falls back to `sum(double(payload)) + numel(payload) * 1e6` when Java
hashing is unavailable, which is not collision-resistant (any permutation of the same characters collides),
and to `opts_json = "{}"` when `jsonencode` fails.

## Evidence

`adapter.py:942-944`:

```python
    @precondition(
        lambda self, coeffs: (
            isinstance(coeffs, np.ndarray)
```

`adapter.py:1024-1029`:

```python
    def _simulate_uncached(
        self,
        coeffs: np.ndarray,
        *,
        opts: dict[str, Any] | None = None,  # noqa: ARG002 - reserved for #4008
    ) -> SimscapeOutput:
```

Reproduction (`../evidence/UD-F/repro_cache.py.txt`, `../evidence/UD-F/repro_adapter2.py.txt` D):

```
model A result tag: 1.0 | after loading model B, result tag: 1.0 | same object returned: True
uncached simulations actually run: [('modelA', None)]
…
PreconditionError: Precondition violation in SimscapeAdapter.simulate_with_coefficients: Failed to evaluate precondition: SimscapeAdapter.<lambda>() got an unexpected keyword argument 'opts'
…
  modelA: key = 485397017b810514…  matlab_version=''
  modelB: key = 485397017b810514…  matlab_version=''
  two different .slx files (same stem) -> identical cache key: True
  _simulate_uncached uses `opts` anywhere after the signature: False
```

## Why It Is Wrong

A cache key must cover every input that changes the output. The model file and `PolynomialInputValues.mat`
are inputs. An option that is hashed but not applied makes two identical simulations look different and,
worse, makes the caller believe a tolerance was applied.

## Impact

Stale results after a model edit or reload in a long-lived process; `opts` cannot be used at all; cache
entries are not invalidated across MATLAB releases when the engine starts lazily.

## Fix Specification

1. Add to `_serialise_model_params`: the resolved model path, the SHA-256 of the `.slx` bytes and of the
   sibling `PolynomialInputValues.mat` (compute once in `load_from_path`).
2. Clear `self._cache` at the start of `load_from_path`.
3. Change the precondition to `lambda self, coeffs, **_: …` (or check inside the body).
4. Forward `opts` to MATLAB as the second argument (see UD-F-03 step 3). Until then, raise
   `SimscapeUnsupportedOperationError` when `opts` is non-empty instead of ignoring it.
5. Set `_matlab_version` wherever `_engine` is first assigned (one helper used by both sites).
6. MATLAB: at `simulate_with_coefficients.m:260` do not use the additive checksum as a key. When Java
   hashing is unavailable, **disable caching** for that call (return a unique key) and warn once. Do the
   same when `jsonencode` fails at `:240` instead of substituting `"{}"`.

## Tests to Add

- `test_cache_not_shared_across_model_files` (the `../evidence/UD-F/repro_cache.py.txt` scenario; fails today).
- `test_simulate_accepts_opts_keyword`.
- `test_opts_reach_engine_or_raise`.

## Acceptance Criteria

- [ ] Two model files with the same stem produce different keys.
- [ ] `simulate_with_coefficients(theta, opts={...})` does not raise `PreconditionError`.
- [ ] No hashed-but-unused input remains.

## Size and Dependencies

S–M. After UD-F-03.

## Reproduction Scripts

- [`repro_adapter2.py.txt`](../evidence/UD-F/repro_adapter2.py.txt)
- [`repro_cache.py.txt`](../evidence/UD-F/repro_cache.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
