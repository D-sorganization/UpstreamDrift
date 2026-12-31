# Inertia View Mass Ledger

Each positive-mass solid in the spec identified by `spec_sha256` contributes once to its body's `mass_by_source_kg`. Zero-mass references stay in `massless_solids`. Mass is frame independent. Unknown, duplicate and mismatched solids contribute to `untraced_mass_kg`. Matching to 1e-9 kg cannot distinguish sources of identical mass.

## Calculation and Provenance

- Multiply each table fraction by subject mass, doubling bilateral segments. Use three trunk parts and omit the aggregate. On full-body-v2 the middle trunk keeps its COMRod name on `trunk_lumbar`.
- Each forearm solid gets half a forearm. Each shoulder link gets 20% of one upper arm. Deduct both links from the upper trunk only for `from_upper_trunk`. The v1 torso joint is a 0.3 kg placeholder.
- Count each legacy leg link once, grouping talus, calcaneus and toes by foot. Individual leg masses lack independent references.
- For v1 and v2, check each hand against its table share, then the fixed 0.5491357853472616 kg in `native_geometry_spec_9967.json`. The 80 kg lifting fixture uses 0.488 kg per hand. Each grip standoff adds 0.01 kg.
- Require the head, shaft and grip declarations to sum to the club total. A rigid club carries all three. For a midpoint chain of N links, the root and tip each carry 1/(2N) of the shaft mass, interior links carry 1/N each and the tip also carries the head. Match each solid to its carrier and mass once.

Sum actual minus target across segments (zero target for extras) and add `table_minus_subject_kg` to obtain `excess_kg`. Without a subject the excess is undefined. Without a complete table, targets and differences are undefined.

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

The rounded values above use `tests/fixtures/club_face/spec_iron7.json`. Require zero untraced mass and closure within 1e-12 kg before rounding. The non-equipment difference is 1.045492 kg. The assumed subject and generic estimate remain unvalidated. This audit leaves dynamics unchanged.

## Reproduction

Run `python3 -m pytest -q tests/unit/body_part_viz/test_inertia_view.py`. Synthetic poses suffice. The optional compiled-model check compares per-body mass, centre of mass and principal moments.
