# #17336: Multi-Choice List Inputs in the Tool Contract Client

Chromium via Playwright on a local Vite server, with the served
`swing_report_package` contract (`GET /tool-contracts/swing_report_package`)
served by a request stub, at a 1280-wide desktop viewport and a 390x844 phone
viewport.

- `before-*.png`: `origin/main` `1c3be4766` — the page refuses the contract with
  `input "checked" is a select without options`.
- `after-*.png`: the same address and contract — the `checked` list renders as a
  multi-select of its 13 catalog items, and the `package` single-choice select is
  unchanged.
