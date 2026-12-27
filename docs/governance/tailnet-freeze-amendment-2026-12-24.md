# Tailnet Access Profile Freeze Amendment (2026-12-24)

- Status: In force
- Date: 2026-12-24
- Authority: Owner directive of 2026-12-24
- Amends: the six-month GUI feature freeze of Repository_Management#3247,
  executed in this repository by #16492
- Sources: epic #17251, Repository_Management#3362, Expert Panel
  `th_33969201bb1d` (3/3 consensus, round 1, medium-high confidence)
- Companion amendment:
  [GUI Feature Freeze Amendment (2026-12-24)](gui-freeze-amendment-2026-12-24.md)
  (epic #17252, ADR-0066)
- Tracking issue: #17251 (slice A0, Milestone 0 of #17251)

## The Freeze as It Stood

#16492 records the freeze in these words: existing GUI and web front ends
become optional clients of the versioned API, with no new GUI feature pull
requests, and bug and regression fixes only (see #15522).

## The Amendment

The owner directive of 2026-12-24 ("fix the parity and phone access issue;
the program must be accessible in multiple ways and usable") admits the
slices of epic #17251 under the freeze, and nothing else. The freeze stays
in force for all other GUI and ingress work.

| Slice | Work                                                                 | Freeze Status                 |
| ----- | -------------------------------------------------------------------- | ----------------------------- |
| A0    | This record (documents only, gate zero)                              | Admitted                      |
| A1    | Failing security tests for the access boundary                       | Admitted, tests only          |
| A2    | Opt-in loopback + tailnet ingress profile (off by default)           | Admitted, no GUI change       |
| A3    | Per-artifact and stream authorization                                | Admitted, no GUI change       |
| A4    | RM#2888 evidence map (private, Repository_Management only)           | Admitted, external private    |
| A5    | Responsive web shell for 1280px and 390x844 (gated on A3 and A4)     | Admitted by amendment         |
| A6    | Real-phone verification check (gated on A3 and A4)                   | Admitted, verification only   |

A5 admits responsive web-shell work scoped strictly to epic #17251, which
the freeze as it stood did not allow. The remaining slices are security,
ingress, authorization, evidence, or verification work and are listed so
the boundary is explicit.

## Design Guardrails (Panel Consensus)

- Keep the loopback bind. The tailnet profile is opt-in and off by default.
  Public ingress remains disabled.
- Tailnet-only ingress reuses `Runner_Dashboard`'s Tailscale identity
  verification pattern.
- Authenticated ingress-to-backend channel, so a local process cannot
  impersonate a user by supplying identity headers.
- Authorize every operation and artifact, including streams and downloads.
- Mandatory security tests: forged headers, missing or revoked identity,
  `tailscaled` unavailable, cross-origin mutations, and unintended listeners.
- Evidence is mapped to private RM#2888 before any compliance claim; the
  evidence map stays private in `Repository_Management` and is never
  committed to this public repository.

## Verification Gates

- At `1280px` wide: split-pane layout.
- At `390x844`: zero horizontal overflow, `44px` touch targets, stacked
  forms, reconnect-safe job progress, and readable artifact previews.
- At both viewports an authorized user launches a job, follows progress,
  and retrieves the artifact.
- On a real phone an unauthorized identity is denied.

## What Stays Frozen

- **No new PyQt6 widgets.** This amendment permits zero PyQt6 widgets,
  dialogs, docks, or tiles.
- **No PyQt6 deletions under this amendment.**
- **No new GUI feature outside #17251 and #17252.** Bug and regression
  fixes remain allowed as before.
- **The deferrals of #16492** are unchanged.

## Standing Holds

This amendment releases no hold. The following stay held: Capture Rig
authoring (a stub ticket only), Sidekick packaging (#14276), the
capsuled-hand pathway, and the canonical driver head (#16387).

## Guardrails

1. **Gate zero.** No code pull request of #17251 merges before the pull
   request that adds this record.
2. **One slice, one pull request**, under 500 changed lines, with the
   failing test committed first.
3. **Private evidence boundary.** Never commit RM#2888 evidence maps or
   private identifiers to this public repository.
4. **No public exposure.** Loopback stays the default; tailnet ingress is
   strictly opt-in.

## Limits of This Record

This record restates the directive as it is written on epic #17251 and on
Repository_Management#3362. It adds no permission those sources do not
state. Where they are silent, the freeze of #16492 applies unchanged.
It does not alter the WIP and red-main gate of #16492, and it notes that
the expert panel could not read private RM#2888 until A4 maps the
proposed security tests to the real requirements.
