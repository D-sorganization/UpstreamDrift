# UD-K-15: Correct the Rotational Shear Term and Gravity Angle in the Heuristic Spinal Load Model

| Field                    | Value                                                                                                                              |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-15`                                                                                                                          |
| Severity                 | Low                                                                                                                                |
| Category                 | scientific-accuracy                                                                                                                |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                               |
| Independent Verification | Not independently re-verified                                                                                                      |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting                                |
| Suggested Issue Template | Physics                                                                                                                            |
| Suggested Labels         | `physics`, `needs-triage`                                                                                                          |
| Size                     | S                                                                                                                                  |
| Suggested Assignee       | Low-level agent                                                                                                                    |
| Wave                     | 3                                                                                                                                  |
| Depends On               | None                                                                                                                               |
| Related                  | `UD-K-05`, `UD-K-12`                                                                                                               |
| Shares Files With        | `UD-K-05`, `UD-K-09`, `UD-K-11`, `UD-K-12`                                                                                         |
| Owner Decision Needed    | No                                                                                                                                 |
| Prior Coverage           | referenced in code as issue #15011 (the model is labelled heuristic); the two points below are not among the disclosed limitations |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                     |

## Locations

- `src/shared/python/injury/heuristic_disclaimers.py` (lines 15-23)
- `src/shared/python/injury/spinal_load_analysis.py` (lines 256-260, 430-431, 447-452)

## Problem

The closed-form model is honestly labelled a heuristic. Two of its terms are nevertheless wrong in kind, and the published limitation text ("fixed 5 cm moment arm and lumbar flexion torque only") does not cover them.

1. The "centrifugal" shear uses `m * omega^2 * r` with `r = trunk_length * position_ratio`, the height of the lumbar level above the pelvis measured _along_ the spine (0.10–0.20 m), and `omega` equal to the lumbar joint's relative axial velocity. For rotation about the spine's long axis the relevant radius is the perpendicular offset of the centre of mass of the upper body from that axis (centimetres), and the relevant rate is the absolute angular velocity of the trunk. The term also grows from L5-S1 to L3-L4, although the mass above shrinks.
2. Gravity compression and anteroposterior shear use `cos` and `sin` of the lumbar joint flexion angle. The split of weight into compression and shear depends on the inclination of the vertebral level to the vertical, which in golf posture comes mostly from hip flexion (roughly 35–45° of forward trunk tilt) and is not the lumbar joint angle.

## Evidence

`spinal_load_analysis.py:447-452`:

```python
            # Additional shear from centrifugal effects during rotation
            # F = m * omega^2 * r
            rotation_omega = rotation_vel[i]
            lever_arm = self.trunk_length * pos_ratio
            centrifugal_shear = mass_above * (rotation_omega**2) * lever_arm
            lateral_shear[i] += centrifugal_shear * 0.5  # Partially contributes
```

`spinal_load_analysis.py:430-431`: `# Compression from body weight (modified by trunk angle)` / `gravity_compression = weight_above * np.cos(flexion[i])`, and `:442`: `ap_shear[i] = weight_above * np.sin(flexion[i])`.

## Why It Is Wrong

Worked example for an 80 kg golfer at L3-L4 (`pos_ratio = 0.40`, `trunk_length = 0.50 m`): `mass_above = 80 * 0.678 * 0.6 = 32.5 kg`, `lever_arm = 0.20 m`. At 10 rad/s (573 deg/s) the term is `0.5 * 32.5 * 100 * 0.20 = 325 N = 0.41` body weights of lateral shear. The shear bands are 0.5 / 1.0 / 1.5 body weights (`:208-210`), so this one term supplies most of the first band on its own. With a perpendicular offset of 0.03 m it would be 49 N (0.06 body weights). For the gravity split, a trunk inclined 40° with a neutral lumbar joint angle gives the model zero anteroposterior gravity shear, where `sin(40°) * weight_above` is 0.64 of the weight above.

## Impact

`lateral_shear`, `peak_shear_bw` and the shear risk band of every `SpinalLoadResult`; under-reported anteroposterior shear in address and impact postures. No caller outside `injury/` today.

## Fix Specification

1. Add optional inputs to `analyze`: `trunk_inclination_rad` (angle between the trunk long axis and the vertical, per frame) and `trunk_axial_angular_velocity_rad_s` (absolute). Use them when present.
2. Gravity: `gravity_compression = weight_above * cos(theta)` and `ap_shear = weight_above * sin(theta)` with `theta = trunk_inclination_rad[i]` when supplied; otherwise keep the lumbar-angle fallback and append ", gravity resolved with the lumbar joint angle because trunk inclination was not supplied" to the result's `limitations`.
3. Rotational term: replace `lever_arm = self.trunk_length * pos_ratio` by a named constant `_UPPER_BODY_COM_OFFSET_M = 0.03` ("assumed perpendicular offset of the upper-body centre of mass from the axial rotation axis; unvalidated") and use the absolute angular velocity when supplied. Remove the unexplained `* 0.5`, or keep it as a named constant with a comment. Alternatively delete the term and state in the limitations that inertial shear is not modelled; choose one and document it.
4. Extend `SPINAL_LOAD_HEURISTIC_LIMITATIONS` to mention both points.
5. Do not change the band values.

## Tests to Add

- `tests/unit/injury/test_unit_spinal_load_analysis.py::test_gravity_split_uses_trunk_inclination` — static posture, inclination 40°, zero torques: `ap_shear == sin(40°) * weight_above`, `compression == cos(40°) * weight_above` within 1e-9.
- `::test_rotational_shear_not_larger_at_higher_level` — same rotation speed: the rotational contribution at L3-L4 is not greater than at L5-S1.
- `::test_limitations_mention_fallback_when_inclination_missing`.

## Acceptance Criteria

- [ ] The rotational shear term no longer uses an along-spine distance as a radius.
- [ ] Gravity components use trunk inclination when it is supplied.
- [ ] The limitation text lists every simplifying assumption that enters a risk band.

## Size and Dependencies

S–M (about 120 lines). Same file as UD-K-05 and UD-K-12; sequence the three PRs.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
