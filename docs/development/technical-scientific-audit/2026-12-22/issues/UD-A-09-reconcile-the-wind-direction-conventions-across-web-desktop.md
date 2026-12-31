# UD-A-09: Reconcile the Wind-Direction Conventions Across Web, Desktop and Help Text

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-09`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | docs-vs-code                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Owner decision first, then low-level agent                                                        |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | None                                                                                              |
| Owner Decision Needed    | Yes — see Fix Specification                                                                       |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/api/routes/ball_flight.py` (lines 72-74)
- `src/config/feature_parity.json`
- `src/shared/python/physics/flight_models.py` (lines 259-267)
- `src/tools/ball_flight_gui/gui.py` (lines 67-68)
- `ui/src/ux/fieldMetadata.ts` (lines 182-183)

## Problem

Three statements of the "wind direction" input disagree. (1) `UnifiedLaunchConditions.get_wind_vector` (web/API
path) has no documented convention and returns `[−w·cos θ, −w·sin θ, 0]`: θ = 0 is a headwind and θ = +90° is a
wind **from the left** (+Y) pushing the ball right. (2) The web field help says θ = 0 is a headwind and "90 deg
from the right". (3) The PyQt desktop tool, the canonical UI by repository policy, uses the opposite convention:
direction the wind blows **toward**, 0° = tailwind, 180° = headwind.

## Evidence

`flight_models.py:259-267`:

```python
    def get_wind_vector(self) -> np.ndarray:
        """Compute the 3D wind velocity vector from speed and direction."""
        return np.array(
            [
                -self.wind_speed * math.cos(self.wind_direction),
                -self.wind_speed * math.sin(self.wind_direction),
                0.0,
            ]
        )
```

`ui/src/ux/fieldMetadata.ts:182-183`:

```
    "shortHelp": "Wind direction in degrees; 0 is a pure headwind.",
    "longHelp": "Direction the wind blows FROM relative to the target line, in degrees.\n0 deg is a headwind, 180/-180 deg a tailwind, 90 deg from the right.\nValid range is [-180, 180] deg.\n",
```

`src/tools/ball_flight_gui/gui.py:67-68`, `:81`:

```python
    the wind blows TOWARD, measured from downrange (+x) toward the left
    (+y).  0° is a pure tailwind, 180° a pure headwind.
    ...
    return np.array([speed_ms * math.cos(theta), speed_ms * math.sin(theta), 0.0])
```

Reproduction (`../evidence/UD-A/t09_misc.py.txt` section D and `../evidence/UD-A/t08_flightmodels.py.txt`; 70 m/s, 12°, 2,700 rpm, 5 m/s wind):

```
wind_direction=0, wind_speed=5: wind vector = [-5. -0.  0.]  carry 217.68 vs calm 230.51
  wind vector = [-0. -5.  0.] ; landing y = -12.36 m (+y is LEFT of target)
```

## Why It Is Wrong

With +Y defined as left (`flight_models.py:146-150`), a wind vector of (0, −5, 0) blows toward the right, i.e.
comes from the left; the ball lands 12.4 m right of the line. The help text promises a wind from the right for the
same input, so the lateral drift a web user sees has the opposite sign to the documentation. Separately, the same
number typed into the desktop and web apps produces opposite head/tail wind.

## Impact

Web/API users entering crosswinds get drift on the opposite side to the documented one (≈ 12 m at 5 m/s for a
driver); users moving between the desktop and web apps get head/tail wind swapped (≈ 13 m of carry at 5 m/s, with
the sign reversed). The feature-parity ledger treats the desktop app as canonical.

## Fix Specification

1. Decide one convention in the code that owns the physics and write it down: recommended is the meteorological
   "from" convention already implemented in `get_wind_vector` (0° = headwind), with the angle measured from the
   target line toward +Y (left), so **+90° = wind from the left**. Put that sentence in the
   `UnifiedLaunchConditions` class docstring next to the `spin_axis_angle` note and in the `get_wind_vector`
   docstring.
2. Correct the web help text to "90 deg is a wind from the left (ball drifts right)". `fieldMetadata.ts` mirrors
   another source ("Default mirrors BallFlightSimulationRequest…"): find the generator/source of that file
   (`grep -rn "wind blows FROM" --include=*.py --include=*.yaml --include=*.json .`) and edit the source, then
   regenerate; edit the `.ts` directly only if it is hand-maintained.
3. Update the `Field(description=...)` for `wind_direction_deg` in `src/api/routes/ball_flight.py:72-74` with the
   same sentence, so the OpenAPI schema carries the convention.
4. Desktop/web parity: either convert in `src/tools/ball_flight_gui/gui.py::build_wind_vector` to the same "from"
   convention (changing the meaning of an existing desktop control — needs a visible label change and a
   `feature_parity.json` update), or keep the desktop control and label both controls unambiguously
   ("Wind from [deg]" vs "Wind toward [deg]"). Record the choice in `src/config/feature_parity.json` and regenerate
   the matrix (`python3 -m scripts.generate_feature_parity_matrix`). This is an owner decision; do not silently
   flip either sign.
5. Do not change `get_wind_vector` signs without a migration note — API clients depend on current behaviour.

## Tests to Add

`tests/unit/physics/test_wind_direction_convention.py`:

- `test_zero_direction_is_headwind`: `get_wind_vector()` for θ = 0 equals (−w, 0, 0); carry shorter than calm.
- `test_plus_90_is_from_left`: θ = +π/2 → vector (0, −w, 0) and landing y < 0.
- `test_api_description_states_convention`: the pydantic field description contains "from the left".
- A UI test (`ui/src/pages/BallFlight.test.tsx`) asserting the help text matches the same phrase.

## Acceptance Criteria

- [ ] Code docstring, API schema description and UI help text state the same convention, and it matches behaviour.
- [ ] Desktop and web either share a convention or label the difference; the parity ledger records which.

## Size and Dependencies

S (docs/labels) or M if the desktop control is converted. Independent.

## Reproduction Scripts

- [`t08_flightmodels.py.txt`](../evidence/UD-A/t08_flightmodels.py.txt)
- [`t09_misc.py.txt`](../evidence/UD-A/t09_misc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
