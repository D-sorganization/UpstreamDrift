# UD-N-02: Remove or Source the "Broadie 2014 Table A.5" Putting Reference Tables

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-02`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | validation-gap                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                                             |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Senior agent or interactive session                                                                              |
| Wave                     | 2                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | `UD-N-10`                                                                                                        |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none (code references issue #14176 for "no reference tour curve ships")                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

True: `putting_validation` states that the Table A.5 values and any expected-putts table are not stored, yet `putting_analytics` ships both under that citation. The file-level provenance (read through a page-fetch tool) cannot describe a book. Overstated: the "negative three-putt probability" at 4 and 5 ft is −0.010, exactly the limit that rounding allows (range −0.020 to 0.000). The stronger oddity is 4 % three-putts at 6 ft against 0 % at 8 ft. Whether the numbers differ from the book could not be checked; the finding relies on recollection there. **Severity Medium:** the only consumers are the default argument of `compare_expected_putts` and one test; no user-facing strokes-gained output uses the tables. **Fix error:** the proposed 0.005 loader tolerance is tighter than the rounding of the two tables; it should be 0.010.

## Locations

- `src/shared/python/putting_analytics/data/make_rates.json` (lines 4, 95-104, 96-103)
- `src/shared/python/putting_analytics/expected_putts.py` (lines 156-162)
- `src/shared/python/putting_analytics/make_rate_reference.py`
- `src/shared/python/putting_analytics/service_sg.py` (lines 20-21)
- `src/shared/python/putting_validation/reference_data.py` (lines 91-92, 98-99)
- `src/tools/putting_analytics_gui/core.py` (lines 9-10)
- `tests/unit/putting_analytics/test_calibration.py` (lines 119-131)

## Problem

Two tables are shipped as "Broadie (2014), Every Shot Counts, Appendix Table A.5": tour expected putts by
distance and tour one-putt percentages. (a) Another module in the same repository declares that those
exact series are **not** stored and that no expected-putts table exists in the repository; the SG service
and the desktop tool say the same. (b) The two tables contradict each other: at 4 ft and 5 ft they imply a
negative three-putt probability, and at 6 ft a 4 % three-putt rate. (c) The file-level provenance says every
table was "transcribed from each page as read through a page-fetch tool", which cannot be true of a book
appendix; the entry's URL is the book's marketing site. A unit test then presents agreement with these
numbers as reproduction of "the Broadie reference".

## Evidence

`expected_putts.py:156-162`:

```python
BROADIE_2014_TOUR_EXPECTED_PUTTS = ExpectedPuttsTable(
    source_id="broadie_2014",
    citation="Broadie, M. (2014). Every Shot Counts. Gotham Books. Appendix Table A.5.",
    population="pga_tour",
    distances_ft=(3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0),
    values=(1.05, 1.14, 1.24, 1.34, 1.50, 1.61, 1.78, 1.87, 2.00),
)
```

`make_rates.json:96-103`: `"id": "broadie_2014", "role": "reference", "metric": "make_pct"`, `"underlying_data": "PGA Tour ShotLink 2004-2012, Appendix Table A.5"`, `"pga_tour": [[3, 96], [4, 85], [5, 75], [6, 70], [8, 50], [10, 40], [15, 24], [20, 14], [30, 7], [40, 4], [50, 3], [60, 2]]`.
`putting_validation/reference_data.py:91-92, 98-99`:

```python
_NO_A5 = f"Table A.5 values are not stored here; {PUTTING_SOURCE_PATH} has only a fit."
_NO_EXPECTED = "No expected-putts-by-distance table exists in this repository."
...
    ("broadie_2014_tour_make_pct", MAKE, _BROADIE, "A.5", "tour", PUB, None, _NO_A5),
    ("broadie_2014_tour_putts", PUTTS, _BROADIE, "-", "tour", PUB, None, _NO_EXPECTED),
```

`service_sg.py:20-21`: "No reference tour curve ships with the tool (#14176), so only the player-relative value is reported."
`putting_analytics_gui/core.py:9-10`: "the tool, like the service, ships no reference make-rate data (see #14176)."
Consistency check (`../evidence/UD-N/t6b_broadie_consistency.py.txt`): expected putts `E = 1·p₁ + 2·p₂ + 3·p₃ + … ≥ 2 − p₁`, so `E − (2 − p₁)` is a lower bound on P(three or more putts):

```
distance_ft | E[putts] expected_putts.py | one-putt % make_rates.json | 2 - p | implied P(3+ putt) = E - (2 - p)
    3       | 1.05                      |  96.0                     | 1.04  | +0.010
    4       | 1.14                      |  85.0                     | 1.15  | -0.010
    5       | 1.24                      |  75.0                     | 1.25  | -0.010
    6       | 1.34                      |  70.0                     | 1.30  | +0.040
    8       | 1.50                      |  50.0                     | 1.50  | +0.000
   10       | 1.61                      |  40.0                     | 1.60  | +0.010
   15       | 1.78                      |  24.0                     | 1.76  | +0.020
   20       | 1.87                      |  14.0                     | 1.86  | +0.010
   30       | 2.00                      |   7.0                     | 1.93  | +0.070
```

The validating test (`test_calibration.py:119-131`): `test_calibrated_tour_reproduces_broadie_reference` asserts RMS < 2.5 points against the `broadie_2014` make table and `max_abs_diff <= 0.10` putts against `BROADIE_2014_TOUR_EXPECTED_PUTTS`.
Refutation attempts: the other tour tables in the same JSON (`golfcom_2019`: 4 ft 91.43, 5 ft 80.72, 6 ft 70.21; `golfmagic_2022`: 5 ft 76) do not agree with 85/75/70 either, so the entry is not a duplicate of another source. I could not fetch the book or any web copy (outbound hosts are blocked). My recollection of the book's table (one-putt 88/77/66 % at 4/5/6 ft, 23 % at 15 ft, 15 % at 20 ft; expected putts 1.04/1.13/1.23 at 3/4/5 ft, 1.98 at 30 ft) differs from the shipped values at 8 of 18 shared points and, unlike the shipped values, satisfies the inequality — but that recollection is unverified and is why this part is labelled Plausible.

## Why It Is Wrong

A table attributed to a named published appendix must be that appendix. Two series from one source table
cannot imply negative probabilities. The repository's validation registry (`putting_validation`) is the
declared authority on which reference series exist and says these do not; the analytics package ships them
anyway and a test uses them as the acceptance reference. The repository's fleet rule is explicit that
unverifiable evidence is deferred, not faked ("Work You Cannot Execute: Defer It, Never Fake It").

## Impact

`compare_expected_putts` (default table), any consumer that reports strokes gained "versus tour" from
`BROADIE_2014_TOUR_EXPECTED_PUTTS`, and the test that certifies the tour preset. A ±0.01–0.02 stroke error
per putt in the baseline is the same order as a tour player's SG-putting per putt, so a wrong baseline
changes the sign of small SG values. The broader cost is credibility: the same package documents elsewhere
that it has no such data.

## Fix Specification

1. Decide ownership in one place: `src/shared/python/putting_validation/reference_data.py` is the registry. Either (A) remove the two tables, or (B) register them there with real provenance. Without the physical book, do (A).
2. (A) Delete `BROADIE_2014_TOUR_EXPECTED_PUTTS` from `putting_analytics/expected_putts.py` and the `broadie_2014` source object from `putting_analytics/data/make_rates.json`. Make `calibration.compare_expected_putts` require an explicit `table` argument (no default). Remove the import in `calibration.py:27`.
3. Replace `test_calibrated_tour_reproduces_broadie_reference` by a test against a source whose provenance is recorded and retrievable (`golfcom_2019` or `golfmagic_2022`, already in the JSON), and rename it accordingly. Do not keep the old thresholds by pointing them at a different table without re-deriving them; compute the residuals at `FitSettings(n=4000, seed=0)` and set the bound to the observed value plus Monte Carlo standard error (state both in the test docstring).
4. Add a loader invariant in `make_rate_reference.py`: when a source has both a make table and an expected-putts table for the same population, assert `E(d) >= 2 − p(d) − 0.005` at shared distances (0.005 = rounding of two-decimal tables) and raise `ValueError` otherwise.
5. Fix the file-level `provenance` string so it describes only web-page sources, and add a per-source `retrieval_method` field (`"web_page"`, `"book_transcription"`, …); reject unknown values in the loader.
6. (B, only if someone has the book) Transcribe Table A.5 with page number, transcriber and date into `putting_validation/reference_data.py`, flip the two `UNAVAILABLE` rows to available, and have `putting_analytics` import the series from there (single source of truth). Add the page image hash or a second-person check to the provenance record. Record the need in the deferred-validation catalog until done.
7. Update `service_sg.py:20-21` and `putting_analytics_gui/core.py:9-10` only if (B) is taken; with (A) they become true again.

## Tests to Add

- `tests/unit/putting_analytics/test_make_rate_reference.py::test_reference_tables_are_mutually_consistent` — for every source/population pair with both metrics, `E >= 2 − p − 0.005`.
- `tests/unit/putting_validation/test_reference_data.py::test_unavailable_series_are_not_shipped_elsewhere` — for each `UNAVAILABLE_SERIES` id, assert no object with a matching `source_id`/population exists in `putting_analytics.make_rate_reference` or `expected_putts`.
- `tests/unit/putting_analytics/test_calibration.py::test_compare_expected_putts_requires_table` — calling without `table` raises `TypeError`.

## Acceptance Criteria

- [ ] `grep -rn "A.5" src/shared/python/putting_analytics` returns nothing (option A) or only an import from `putting_validation` (option B).
- [ ] `putting_validation` and `putting_analytics` agree on which reference series exist (new test passes).
- [ ] No test name or docstring claims reproduction of Broadie 2014 unless the registry marks the series available.
- [ ] `make_rates.json` provenance text matches how each source was actually obtained.

## Size and Dependencies

S–M (≈120 lines including tests). Independent of the other findings; coordinate with UD-N-10 (same test file).

## Reproduction Scripts

- [`t6b_broadie_consistency.py.txt`](../evidence/UD-N/t6b_broadie_consistency.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
