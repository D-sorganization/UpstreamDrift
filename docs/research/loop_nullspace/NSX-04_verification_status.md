# NSX-04 Torque Capacity Verification Status

Refs issue **#12553**. The `capacity_for` loader and
`src/config/loop_nullspace_registry.json` torque-capacity table are **code-complete
on main**. Remaining work is **source verification**: reading cited tables and
either promoting `UNVERIFIED` slots to `VERIFIED` or keeping them `ASSUMED` with
an explicit rationale.

## Inventory (Re-Anchor by Symbol)

These counts are pinned by
`tests/unit/loop_nullspace/test_nsq04_verification_status_12553.py`. They supersede
the stale snapshot in issue **#12553** (82 entries / 30 verified / 52
unverified).

| Measure | Value |
| --- | --- |
| Total `torque_capacity` entries | 94 |
| `VERIFIED` | 60 |
| `UNVERIFIED` (all `assumed: true`) | 34 |

Invariants enforced in CI:

- Every `VERIFIED` row has a non-empty `source.citation_id`.
- Every `UNVERIFIED` row has `citation_id: null` and non-empty `source.note` plus
  `rationale` (see `test_every_unverified_slot_has_a_specific_reason` in
  `tests/unit/loop_nullspace/test_capacity.py`).
- Every `VERIFIED` row has a reproducing test. The printed-value table
  `tests/unit/loop_nullspace/_cited_capacity_values.py` records, per
  `(joint_slot, direction)`, the citation id, the numbers as the source prints
  them and the rule that turns them into the stored capacity (absolute N·m,
  summed N·m, Anderson 2007 C1 × body weight × height, mean N·m/kg, or a
  cohort-normalized N·m). `test_capacity_cited_values_12553.py` requires that
  table to equal the `VERIFIED` set (60 of 60 rows), that each printed number is
  quoted in `source.location` (for Anderson C1 rows: the named Table 3 row and
  the stored coefficient), and that `capacity_for` reproduces the value at the
  78.0 kg / 1.71 m reference subject. Promote a row by adding its table entry
  first (red), then the registry row.

## Evidence Intake: Rev1 Torque-Capacity Drop

The Gemini Tasks `rev1` drop is checked in verbatim at
`docs/research/loop_nullspace/evidence/torque_capacity_rev1/`:

| Measure | Value |
| --- | --- |
| Data rows | 97 |
| Distinct DOIs | 17 |
| `N·m` / `N·m/kg` / normalized rows | 63 / 18 / 16 |
| Rows with an `UNVERIFIED` value | 29 |
| Rows with a verified ISB frame | 0 |

`MANIFEST.json` pins the SHA-256 and byte count of
`torque_capacity_table.csv`; `tests/unit/loop_nullspace/test_gemini_tasks_12553_torque_capacity_rev1.py`
enforces the byte pins, the 14-column schema, DOI and locator completeness, the
per-unit ranges, and an explicit paywall/truncation/plot reason on every
`UNVERIFIED` value.

The drop is evidence only. Every row leaves `isb_frame` `UNVERIFIED`, so no row
can yet be mapped onto a registry joint slot. Registry statuses, `capacity_for`
and the reward-side schema are unchanged; promoting a slot still requires
reading the cited table and recording the verified frame.

## Open Work

Per issue **#12553**: all 16 anatomical lower-limb slots (hip adduction,
hip rotation, subtalar, MTP) are either `VERIFIED` or explicitly `ASSUMED` with
rationale — see `test_anatomical_torque_capacity_slots_resolved`.
MTP toe extension (negative) and virtual input slots still lack primary literature.
Hill-type muscle/tendon force–length data (board items UD-09/10) are tracked
elsewhere (**#12723** / **#12593**), not in this issue.

## Related Contracts

- Registry schema and loader postconditions:
  `docs/research/loop_nullspace/contracts.md` (section **NSX-04 Torque
  Capacity**).
- Implementation: `src/shared/python/loop_nullspace/capacity.py`.
