# GUI Feature Freeze Amendment (2026-12-24)

- Status: In force
- Date: 2026-12-24
- Authority: Owner directive of 2026-12-24
- Amends: the six-month GUI feature freeze of Repository_Management#3247,
  executed in this repository by #16492
- Sources: epic #17252, Repository_Management#3363, Expert Panel
  `th_33969201bb1d` (3/3 consensus, approve with guardrails)
- Decision record: [ADR-0066](../adr/0066-api-first-parity-reference.md)
- Tracking issue: #17265 (slice B0, Milestone 0 of #17252)

## The Freeze as It Stood

#16492 records the freeze in these words: existing GUI and web front ends
become optional clients of the versioned API, with no new GUI feature pull
requests, and bug and regression fixes only (see #15522).

## The Amendment

The owner directive of 2026-12-24 admits the slices of epic #17252 under the
freeze, and nothing else. The freeze stays in force for all other GUI work.

| Slice    | Work                                                                              | Freeze Status           |
| -------- | --------------------------------------------------------------------------------- | ----------------------- |
| B0       | This record and ADR-0066 (documents only)                                         | Admitted                |
| B1       | Generated parity matrix: API, PyQt6 and web, as a CI artifact                     | Admitted, no GUI change |
| B2 to B4 | Golden-output fixtures, then extraction with PyQt6 rewired to call the core       | Admitted, no new widget |
| B5       | Schema and UI-hints contract in the API                                           | Admitted, no GUI change |
| B6       | One generic schema-driven tool page in the React/Tauri client                     | Admitted by amendment   |
| B7 to B8 | Shared viewers in the React/Tauri client, one per pull request                    | Admitted by amendment   |
| B9       | Node-scoped services with allowlisted operations for MATLAB and Docker            | Admitted, owner open    |
| B10      | Per-tool PyQt6 retirement checklist                                               | Admitted, checklist only |

B6, B7 and B8 add web client surfaces, which the freeze as it stood did not
allow. They are the substance of this amendment. The other slices were already
compatible with the freeze and are listed so the boundary is explicit.

## What Stays Frozen

- **No new PyQt6 widgets.** An extraction may rewire an existing widget to
  call a headless core. It may not add a widget, a dialog, a dock or a tile.
- **No PyQt6 deletions under this amendment.** Each deletion is its own pull
  request and is owner-gated per tool, after the retirement criteria of
  ADR-0066 pass.
- **No new GUI feature outside #17252**, in either client. Bug and regression
  fixes remain allowed as before.
- **The deferrals of #16492** (instructor features, full impact FEA and the
  Months 6 to 12 items) are unchanged.

## Standing Holds

This amendment releases no hold. The following stay held: Capture Rig
authoring (a stub ticket only), Sidekick packaging (#14276), the capsuled-hand
pathway, and the canonical driver head (#16387).

## Guardrails

1. **Gate zero.** No code pull request of #17252 merges before the pull
   request that adds this record.
2. **One slice, one pull request**, under 500 changed lines, with the failing
   test committed first.
3. **Fixtures before extraction.** Recorded outputs are captured as golden
   fixtures in their own pull request before the extraction that they pin.
4. **Dual viewport.** Each web surface is verified at 1280 px wide and at
   390x844.
5. **Sub-issue per slice**, linked to #17252, filed before the slice is coded.

## Limits of This Record

This record restates the directive as it is written on epic #17252 and on
Repository_Management#3363. It adds no permission those sources do not state.
Where they are silent, the freeze of #16492 applies unchanged. It does not
alter the WIP and red-main gate of #16492, and it does not settle ownership of
the B9 service contracts, which #17252 leaves to the owner or the Board.
