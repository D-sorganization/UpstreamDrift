# #17336: Multi-Choice Inputs on the Generic Tool Page

Headless Chrome via Playwright on a local Vite server, with `listContract()` from `ui/src/test/toolContractExample.ts` served by a request stub. Its `engines` and `checked` inputs are the list inputs the server really serves.

- `before-*.png`: the page refused any contract with a list select.
- `after-*.png`: the same contract, with `drake` chosen beside the default `pendulum_stub`.
