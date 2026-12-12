---
issue: 15684
summary: "club-fitting outputs carry EI provenance and the owner disclosures from the flex sweep into the shaft report"
---

The registration half of this slice is split out: the feature-parity entries, the regenerated
atlas/baseline/matrix/migration artifacts and the #16492 freeze test live in #16582 so each
PR stays under the 500-line size gate. This PR keeps the EI provenance and disclosure code
with its unit tests.
