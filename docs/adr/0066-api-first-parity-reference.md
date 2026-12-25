# ADR-0066: The Headless API Is the Parity Reference

- Status: Accepted
- Date: 2026-12-24
- Decision Authority: Owner directive of 2026-12-24, following Expert Panel
  `th_33969201bb1d` (3/3 consensus, approve with guardrails), as recorded on
  epic #17252 and Repository_Management#3363
- Related Issues/PRs: #17252, #17265, #16492, #14264, #7221,
  Repository_Management#3363, Repository_Management#3247
- Supersedes: the canonical-host clause of
  [ADR-0028](0028-react-tauri-launcher-parity.md)

## Context

Two rules pointed in different directions.

- [ADR-0028](0028-react-tauri-launcher-parity.md) and the feature parity
  registry (`src/config/feature_parity.json`) make the PyQt6 application the
  reference: a feature exists when PyQt6 has it, and the React/Tauri client
  must then match.
- Repository_Management#3247, executed here by #16492, makes the headless core
  the product and both interfaces optional clients of a versioned API.

Under the first rule every feature is built in Qt and built again for the web,
so the web client trails by definition. Under the second a feature exists once
the API serves it, and each client is a view.

Phase 1 of #16492 moves logic out of files that import PyQt6. Where that logic
lands decides whether a web client can reach it, so the reference had to be
settled before the extractions, not after.

ADR-0028 left a door open: a tool that ships as a web route may opt into a
web-native host. This ADR uses that door.

## Decision

1. **Reference.** Parity is measured against the versioned headless API. A
   capability exists when the API serves it. The PyQt6 application and the
   React/Tauri client are both clients of that API, and neither is the
   reference.
2. **End State.** One client codebase: the React application, shipped through
   the Tauri shell on the desktop and through a browser elsewhere. Tools that
   are a parameter panel, a run and a result are served by one generic
   schema-driven tool page and shared viewers, not by one bespoke screen per
   tool.
3. **Extraction Target.** Logic that leaves a PyQt6 file lands in a headless
   core module that imports neither PyQt6 nor Node. The PyQt6 widget is
   rewired to call that core and stays a thin wrapper. Recorded outputs are
   captured as golden fixtures before an extraction, in a separate pull
   request.
4. **Retirement Rule.** A PyQt6 tool retires only after all of these pass in
   both clients: output parity, cancellation, failure flows, artifact access
   and authentication, and dual-viewport Playwright tests (1280 px wide and
   390x844). Nothing retires by date. Each PyQt6 deletion is its own pull
   request and stays owner-gated per tool.
5. **Host-Bound Tools.** Tools tied to host hardware or host software (MATLAB,
   Docker) stay on the host as node-scoped services with allowlisted
   operations behind the API. Ownership of those service contracts is not
   settled by this ADR; it is the open point on #17252.

### What ADR-0028 Keeps

The multi-window launch path of ADR-0028 stays in force for every tile whose
`web.mode` is `native-window`, and so do its launcher window registry,
manifest reconciliation and focus menu. Only the clause that makes PyQt6 the
canonical host, and therefore the parity reference, is superseded.

### What This ADR Does Not Do

- It does not lift the GUI feature freeze. The freeze amendment is recorded in
  [GUI Feature Freeze Amendment (2026-12-24)](../governance/gui-freeze-amendment-2026-12-24.md).
- It does not retire, delete or deprecate any PyQt6 tool.
- It does not change `src/config/feature_parity.json`, its loader, its tests
  or its generated matrix. Those still gate CI as written until slice B1 of
  #17252 replaces them with the generated API, PyQt6 and web matrix.
- It does not release any standing hold.

## Alternatives Considered

1. Keep PyQt6 as the reference (the ADR-0028 status quo). Rejected: every
   feature is built twice, it contradicts Repository_Management#3247, and the
   native-window tiles stay unreachable from a browser or a phone.
2. Port each PyQt6 tool by hand and keep both clients. Rejected: the largest
   total cost and a permanent double cost for every later feature.
3. Retire the web client and keep PyQt6 only. Rejected: no browser or phone
   access, and the core could not be offered without a Qt installation.

## Consequences

- Positive: one implementation per capability; each migrated tile becomes
  reachable from desktop, browser and phone through one code path.
- Positive: the Phase 1 extractions of #16492 have a defined landing place.
- Negative: two clients coexist for many months. Large tools such as Model
  Explorer and Capture Rig are programs of their own.
- Negative: that most tools fit one generic page is a hypothesis. A browser
  renderer may not match a native engine viewer.
- Follow-ups: slices B1 to B10 of #17252. #14264 closes only when the parity
  matrix shows zero PyQt6-only rows.

## Validation

This ADR is a decision record; it adds no test. The decision is verified by
the slices that implement it:

- B1 generates the API, PyQt6 and web parity matrix as a CI artifact.
- The core and shell boundary of #16492 fails CI when a headless core module
  imports PyQt6 or Node.
- Each extraction is pinned by golden fixtures recorded before it.
- Each retirement is gated on the criteria in Decision item 4.

`python3 scripts/ci/check_adr_numbering.py` keeps this ADR number unique.
