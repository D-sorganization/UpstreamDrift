---
issue: 18408
summary: "drape exported torso frames through a reproducible command with bind-skin protection"
---

## Handoff

Branch: `fix/18408-posed-torso-drape`; PR: #18421.
Commit: use the PR head containing this fragment.
Repair: merge main normally; preserve the prior unit marker and fragment rename.
The tracked package command processes all posed frames into a fresh archive.
Bind-chest selection protects a forearm posed beside the shirt from deformation.
TDD: missing entry point, missing rest-skin contract and forearm preservation
failed first; the seven synthetic tests now pass, including evaluated cuff,
contact-distance and ROM checks. No private fixtures or renders were used.
Validation: full-tree Ruff, targeted mypy, fragment and suite-marker gates,
design-manual governance and DbC/core/utils scope; optional dependencies skip.
`scripts.pre_pr` is absent. Appearance receipts remain explicitly unvalidated;
private evaluated-mesh/render acceptance and package promotion remain separate.
Next step: independent exact-head PASS and safe arming after green checks.
