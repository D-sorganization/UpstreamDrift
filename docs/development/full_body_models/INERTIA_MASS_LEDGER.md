# Inertia View Mass Ledger

The inertia export accounts for the exact spec identified by `spec_sha256`.
The iron reference is `tests/fixtures/club_face/spec_iron7.json`. Its subject
mass is assumed. The table-derived estimate remains unvalidated. No capture,
pose, fit, replay or rendering is needed to account for the masses.

## Calculation and Provenance

Each positive-mass solid contributes once in kg. Mass is frame independent.
The solid table records `mass_source` and `mass_segment`. Each body's
`mass_by_source_kg` sums those contributions within the body, even when
the hands and club share a rigid body. Zero-mass references remain in
`massless_solids`. Unrecognized sources contribute to `untraced_mass_kg`.

The subject's segment table supplies mass fractions. Multiply by subject
mass and count each limb twice. Use the three trunk parts, omitting the
aggregate trunk. Check each body component once. Each forearm solid gets half
a forearm. Each shoulder link gets 20% of one upper arm. Subtract both
links from the upper trunk only under `from_upper_trunk`. The torso
joint is a 0.3 kg placeholder. Count each legacy leg link once and group
the talus, calcaneus and toes by foot. The spec supplies no independent
per-link leg masses, so their individual masses are unverified.

The iron fixture uses fixed grip hands of 0.5491357853472616 kg each from
`native_geometry_spec_9967.json`. For a full-body-v1 grip, check the mass
against the single-hand table share first, then the fixed reference. The
80 kg lifting fixture has two table-derived hands of 0.488 kg each.
Each grip standoff accounts for 0.01 kg.

Count the clubhead, rigid shaft and grip as equipment only when the declared
component masses sum to the declared club total and the solid matches its
component mass. Use the club partition tolerance of 1e-9 kg for mass matches.
Each component and each hand or standoff can be counted once. Extra solids,
duplicates and mismatched masses remain untraced. These checks infer the
source from the specification and cannot distinguish identical mass values.

For each segment, subtract its target from the sum of solid masses. Items
outside the anatomical table have a zero target. Adding all signed differences
and `table_minus_subject_kg` yields `excess_kg`. This keeps table rounding
visible. A missing subject leaves the excess undefined. An incomplete table
leaves the segment targets and differences undefined.

## Iron Reference

| Group | Model Mass (kg) | Target (kg) | Difference (kg) |
| --- | ---: | ---: | ---: |
| Trunk, Head, Upper Arms and Forearms | 46.066800 | 46.066800 | 0.000000 |
| Shoulder Links | 0.845520 | 0 | +0.845520 |
| Hands | 1.098272 | 0.951600 | +0.146672 |
| Thighs | 19.600808 | 22.089600 | −2.488792 |
| Shanks | 7.812802 | 6.754800 | +1.058002 |
| Feet | 3.301291 | 2.137200 | +1.164091 |
| Torso Joint and Standoffs | 0.320000 | 0 | +0.320000 |
| Bare Iron | 0.428000 | 0 | +0.428000 |
| Total | 79.473492 | 78.000000 | +1.473492 |

Values are rounded for display. Require zero untraced mass and closure to
1e-12 kg in the unrounded reference. The non-equipment difference is
1.045492 kg. These results diagnose the existing model without changing its
inertias or establishing the accuracy of its dynamics.

## Reproduction

Run `python -m pytest -q tests/unit/body_part_viz/test_inertia_view.py`.
The ledger tests use synthetic poses. The optional compiled-model check
also compares per-body mass, centre of mass and principal moments.
