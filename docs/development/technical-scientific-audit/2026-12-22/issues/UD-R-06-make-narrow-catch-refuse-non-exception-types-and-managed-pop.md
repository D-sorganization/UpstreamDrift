# UD-R-06: Make `narrow_catch` Refuse Non-`Exception` Types and `managed_popen` Raise on Timeout

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-06`                                                                   |
| Severity                 | Medium                                                                      |
| Category                 | implementation-bug                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | M                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 2                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | None                                                                        |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-020 (Medium) — **still present**, code unchanged                       |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `src/shared/python/core/process_safety.py` (lines 278-284)

## Problem

These are the helpers `CLAUDE.md` tells every contributor to use instead of `except Exception: pass` and raw
`Popen`. (a) `narrow_catch` rejects `Exception` but accepts `BaseException`, `KeyboardInterrupt` and
`SystemExit`, and then swallows them; its error message says "must be an Exception subclass" while the check
is `issubclass(exc_type, BaseException)`. (b) `managed_popen(..., timeout=T)` kills the child on timeout and
returns normally; the caller cannot tell a timeout from success except by inspecting a negative return code,
and a non-zero exit is only logged.

## Evidence

`process_safety.py:278-284`:

```python
    for exc_type in exception_types:
        if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
            raise TypeError(f"{exc_type!r} must be an Exception subclass")
        if exc_type is Exception:
            raise ValueError(
                "catching bare Exception defeats the purpose of narrow_catch; "
                "list the specific types you expect"
```

`:150-156`:

```python
    except subprocess.TimeoutExpired:
        logger.warning(
            "subprocess %s did not exit within %ss; terminating",
            proc.args,
            timeout,
        )
        _cleanup_process(proc, kill_timeout=kill_timeout)
```

Reproduction (`../evidence/UD-R/repro_f020.py.txt`):

```
narrow_catch(Exception)      -> ValueError (rejected): catching bare Exception defeats the purpose of narrow_catch;
narrow_catch(BaseException)  -> accepted; KeyboardInterrupt swallowed: True
narrow_catch(KeyboardInterrupt, SystemExit) -> SystemExit swallowed: True
managed_popen(sleep 10, timeout=0.3) -> no exception; returncode=-15; elapsed=0.3s
```

29 call sites of the two helpers exist under `src/` outside this module.

## Why It Is Wrong

The docstring contract (`:268-269`) is "TypeError: If any entry ... is not an Exception subclass". Swallowing
`KeyboardInterrupt`/`SystemExit` prevents Ctrl-C and interpreter shutdown (Python docs, "Built-in Exceptions":
these derive from `BaseException` precisely so that `except Exception` does not catch them). For
`managed_popen`, `subprocess.run(..., timeout=T)` raises `TimeoutExpired` after killing the child; a helper
that mirrors it but returns normally turns a hung solver into an apparently completed run.

## Impact

Any caller that treats "context manager exited" as "subprocess finished" proceeds with missing or partial
output after a timeout. A too-broad `narrow_catch` is accepted by the ratchet as compliant.

## Fix Specification

File: `src/shared/python/core/process_safety.py` (UpstreamDrift-owned; no Tools counterpart).

1. In `narrow_catch`, change the type check to `issubclass(exc_type, Exception)` and add an explicit rejection:
   `if exc_type in (Exception, BaseException): raise ValueError(...)`. A type that derives from
   `BaseException` but not `Exception` (`KeyboardInterrupt`, `SystemExit`, `GeneratorExit`) must raise
   `TypeError` with the existing message.
2. Add a keyword to `managed_popen`: `check_timeout: bool = True`. In `_wait_or_terminate`, after
   `_cleanup_process(...)`, raise `subprocess.TimeoutExpired(proc.args, timeout)` when `check_timeout` is true.
   Thread the flag through. Callers that deliberately use the timeout as a "kill after T" (search the 29 call
   sites for `timeout=` and read each) must pass `check_timeout=False` in the same PR.
3. Add a keyword `check: bool = False`; when true and `proc.returncode != 0` after a normal exit, raise
   `subprocess.CalledProcessError(proc.returncode, args_list)`. Keep the default `False` so existing behaviour
   for non-zero exits is unchanged, but log at `error` instead of `warning`.
4. Update the docstrings and `docs/adr/` ADR-0016 text if it describes the old behaviour.
5. Do not change `safe_gather`.

## Tests to Add

`tests/unit/core/test_process_safety_contracts.py`:

- `test_narrow_catch_rejects_base_exception` — `narrow_catch(BaseException, log_message="x")` → `ValueError` at entry.
- `test_narrow_catch_rejects_keyboard_interrupt_and_system_exit` — each → `TypeError` at entry.
- `test_narrow_catch_still_catches_listed_exception` — `narrow_catch(ValueError, ...)` swallows `ValueError`, lets `KeyError` through.
- `test_managed_popen_timeout_raises` — `[sys.executable, "-c", "import time; time.sleep(10)"]`, `timeout=0.3` → `subprocess.TimeoutExpired` within 2 s and `proc.returncode is not None`.
- `test_managed_popen_timeout_opt_out` — same with `check_timeout=False` → no exception, negative return code.
- `test_managed_popen_check_raises_on_nonzero` — `sys.exit(3)` child with `check=True` → `CalledProcessError`.

## Acceptance Criteria

- [ ] `repro_f020.py` shows `TypeError`/`ValueError` for the three `narrow_catch` cases and `TimeoutExpired` for the timeout.
- [ ] Every existing `managed_popen(..., timeout=...)` call site was read and either handles `TimeoutExpired` or passes `check_timeout=False`.
- [ ] All six tests pass.

## Size and Dependencies

M (helper change is S; the call-site review makes it M). Independent.

## Reproduction Scripts

- [`repro_f020.py.txt`](../evidence/UD-R/repro_f020.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
