# UD-R-12: Make Tests That Import `PyQt6` Skip, Not Pass, When Only the MagicMock Stub Exists

| Field                    | Value                                                                                  |
| ------------------------ | -------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-12`                                                                              |
| Severity                 | Medium                                                                                 |
| Category                 | validation-gap                                                                         |
| Auditor Confidence       | Confirmed-By-Reading                                                                   |
| Independent Verification | Not independently re-verified                                                          |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review            |
| Suggested Issue Template | Bug                                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                                  |
| Size                     | M                                                                                      |
| Suggested Assignee       | Low-level agent                                                                        |
| Wave                     | 2                                                                                      |
| Depends On               | None                                                                                   |
| Related                  | None                                                                                   |
| Shares Files With        | None                                                                                   |
| Owner Decision Needed    | No                                                                                     |
| Prior Coverage           | F-UD-009 (Medium) — **partly fixed**: a skip list for stub-backed GUI tests exists; it |
| Baseline Commit          | `06eb3654b6e3`                                                                         |

## Locations

- `tests/conftest.py` (lines 197-321, 457-461)

## Problem

When real PyQt6 is absent, `conftest.py` installs a `MagicMock` tree as `sys.modules["PyQt6"]`. A hand-written
path list (`_FAKE_PYQT6_GUI_TESTS`) then skips GUI tests under those paths. Tests outside the list that import
`PyQt6` still run against the mock, where every widget call "succeeds".

## Evidence

`tests/conftest.py:457-461` and `:595-597`:

```python
_FAKE_PYQT6_GUI_TESTS = (
    "tests/launchers",
    "tests/shared/wave7_python_core/test_theme_typography.py",
    "tests/imports/test_gui_import_boundaries.py",
    "tests/unit/launcher",
```

```python
    skip_marker = pytest.mark.skip(
        reason="real PyQt6 is unavailable; GUI tests must not pass against stubs"
    )
```

Static count at this checkout: 382 test files contain a `PyQt6` import statement; 155 fall under a
`_FAKE_PYQT6_GUI_TESTS` prefix; 2 have their own guard; **225 have neither** (largest groups:
`tests/tools/capture_rig` 39 files, `tests/unit/engines` 32, `tests/unit/tools` 26).

## Why It Is Wrong

The skip reason in the repository's own code states the rule: GUI tests must not pass against stubs. A path
allow-list cannot keep up with new test files; the property that matters ("this test touched the fake
module") is detectable at run time.

## Impact

On any lane without real PyQt6 (the dependency-light unit lanes), up to 225 test files can report green
while asserting on `MagicMock` return values.

## Fix Specification

File: `tests/conftest.py`.

1. Keep the stub (it is needed so that import-time side effects of mixed modules do not crash collection),
   but make use of it visible: give the stub root a module-level counter, e.g. implement
   `pyqt_mock.__getattr__` through a small class `_FakeQtModule(types.ModuleType)` whose `__getattr__`
   records `request.node.nodeid` of the currently running test (set from an autouse fixture) in a set
   `_FAKE_QT_TOUCHED`.
2. Add an autouse fixture `_fail_on_fake_qt_use` that, after each test, calls
   `pytest.skip("real PyQt6 is unavailable; test exercised the PyQt6 stub")` when the test's node ID is in
   `_FAKE_QT_TOUCHED` and the test would otherwise have passed. Implement with a
   `pytest_runtest_makereport` hookwrapper so a _passed_ call phase is rewritten to _skipped_; failures stay
   failures.
3. Simpler acceptable alternative: at collection time, in `_skip_fake_pyqt6_gui_items`, skip every item whose
   module object has an attribute bound to the fake module or one of its children
   (`getattr(obj, "__ud_fake__", False)` on module globals, checking `item.module.__dict__.values()` and the
   modules they import one level deep), instead of matching paths. Then delete `_FAKE_PYQT6_GUI_TESTS`.
4. Emit one summary line at session end: "N tests skipped because PyQt6 is stubbed", so the count is visible
   in CI logs.
5. Do not remove tests from collection (`collect_ignore`) — they must appear as skipped.

## Tests to Add

`tests/unit/test_fake_pyqt6_skip_contract.py` using `pytester`: with `PyQt6` forced absent, a generated test
file outside every listed path that does `from PyQt6.QtWidgets import QWidget; QWidget()` and
`assert True` is reported **skipped**, not passed; a generated test that does not touch Qt is reported
passed.

## Acceptance Criteria

- [ ] With real PyQt6 unavailable, no test that touches `PyQt6` is reported as passed.
- [ ] The path list `_FAKE_PYQT6_GUI_TESTS` is gone or is only an optimisation.
- [ ] The `pytester` contract test passes.

## Size and Dependencies

M. Independent. Expect the skipped count on dependency-light lanes to rise; that is the point.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
