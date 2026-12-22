# UD-N-06: Apply the Slope Correction in the Virtual Stimpmeter

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-06`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | scientific-accuracy                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Physics                                                                                                          |
| Suggested Labels         | `physics`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | None                                                                                                             |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `src/shared/python/putting_dynamics/stimpmeter.py` (lines 22-27, 239, 24-27)
- `src/sim_run/putting_core_tools.py` (lines 185-189)
- `tests/unit/putting_dynamics/test_stimpmeter.py` (lines 101-119)

## Problem

`measure_stimp_ft` reports the arithmetic mean of the uphill and downhill roll-outs and the module
docstring says this "cancels any residual slope under the test patch". It does not: the arithmetic mean
overstates green speed on a slope, by 1.7 % at 1 %, 7 % at 2 % and 17 % at 3 % for a stimp-10 green. The
slope-corrected reading used with the Stimpmeter is the harmonic form `2 S↑ S↓ / (S↑ + S↓)`, which is exact
for this model.

## Evidence

`stimpmeter.py:24-27` (docstring): "…reports the stimp reading as the average of the two directions' average rollouts -- this cancels any residual slope under the test patch."
`stimpmeter.py:239`: `stimp_ft = 0.5 * (forward_ft + backward_ft)`.
Reproduction (`../evidence/UD-N/t2_stimp_engine.py.txt`; planar surfaces built with `mu_roll0 = stimp_to_rolling_mu(10.0)`):

```
== Virtual stimpmeter on a sloped green (true stimp 10.0)
grade 0%: down 10.000 up 10.000 measure_stimp_ft 10.000 (analytic arith 10.000) Brede 10.000
grade 1%: down 11.461 up 8.869 measure_stimp_ft 10.165 (analytic arith 10.165) Brede 10.000
grade 2%: down 13.423 up 7.968 measure_stimp_ft 10.695 (analytic arith 10.696) Brede 10.000
grade 3%: down 16.195 up 7.233 measure_stimp_ft 11.714 (analytic arith 11.714) Brede 10.000
```

The MCP tool `putting_stimpmeter` returns `measure_stimp_ft(surface)` for a caller-supplied (possibly sloped) surface (`putting_core_tools.py:185-189`). The slope tests only assert that the average differs from, and lies between, the two single-direction values (`test_stimpmeter.py:101-119`).

## Why It Is Wrong

With constant deceleration, `S↓ = v²/(2g(mu − k s))` and `S↑ = v²/(2g(mu + k s))` (k = 5/7 here), while the
level reading is `S = v²/(2 g mu)`. Then `1/S↓ + 1/S↑ = 2/S`, so `S = 2 S↑ S↓/(S↑ + S↓)` exactly, and the
arithmetic mean is `S / (1 − (k s/mu)²) > S`. This is the slope correction published for the Stimpmeter by
A. D. Brede ("Measurement of green speed on sloped putting greens", USGA Green Section Record, 1991) and
printed in the USGA Stimpmeter instruction booklet; the repository's own closed form reproduces it to four
digits (column "analytic arith").

## Impact

Anything that calibrates or reports green speed with the virtual Stimpmeter on a non-level patch: the MCP
tool, green-spec round-trip checks, and any workflow that tunes `mu_roll0` until the virtual reading matches
a target (it would produce a green that is too slow by the same factor). Level greens are unaffected.

## Fix Specification

1. In `measure_stimp_ft`, replace line 239 by `stimp_ft = 2.0 * forward_ft * backward_ft / (forward_ft + backward_ft)`.
2. Add a keyword `method: Literal["brede", "arithmetic"] = "brede"`; `"arithmetic"` keeps the old value for callers that want the uncorrected two-direction mean. Validate the argument.
3. Rewrite the docstring paragraph: the arithmetic mean only removes slope to first order; the default is the Brede slope correction, exact for constant deceleration; cite Brede (1991).
4. In the MCP tool, return `{"measured_stimp_ft": …, "method": "brede", "downhill_ft": …, "uphill_ft": …}` so a caller can see the asymmetry (add fields; do not rename the existing one).
5. Keep the USGA flatness caveat in the docstring: if the two directions differ by more than a chosen fraction (e.g. `max/min > 1.5`, roughly a 2 % slope at stimp 10) include `"slope_warning": true` in the tool result.

## Tests to Add

`tests/unit/putting_dynamics/test_stimpmeter.py`:

- `test_slope_corrected_reading_recovers_level_stimp` — for grade ∈ {1, 2, 3} % and stimp ∈ {8, 10, 12}, `measure_stimp_ft(planar)` equals the stimp within 0.5 % (closed form above).
- `test_arithmetic_method_matches_closed_form_bias` — `method="arithmetic"` equals `S / (1 − ((5/7) s / mu)²)` within 0.1 %.

## Acceptance Criteria

- [ ] Reproduction prints 10.000 in the `measure_stimp_ft` column for all four grades.
- [ ] Docstring no longer claims the arithmetic mean cancels slope.
- [ ] Existing flat-green test unchanged and passing.

## Size and Dependencies

S (≈40 lines). Independent.

## Reproduction Scripts

- [`t2_stimp_engine.py.txt`](../evidence/UD-N/t2_stimp_engine.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
