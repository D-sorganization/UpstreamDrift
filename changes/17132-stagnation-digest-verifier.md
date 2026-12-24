---
issue: 17132
summary: "Add verify_digest forged-record verifier for the fleet stagnation digest: recomputes S1/S2/S5 verdicts and summary counts, rejects fabricated ages and NaN/bool thresholds"
---

# Fleet Stagnation Digest Verifier (#17132)

Adds `verify_digest` to the read-only stagnation digest: it recomputes S1/S2/S5 elapsed verdicts from `generated_at`/`last_progress_at`/`threshold_hours` (relative tolerance 1e-9), rejects fabricated ages on unknown rows, NaN/bool/non-finite thresholds and counts, and re-derives summary counts, reporting named discrepancies for forged records without mutating the digest. Failing-first forged-record tests cover flipped state, invented age, fabricated unknown age, inflated summary, and NaN threshold.

Every remaining unpinned discrepancy site now has a forged-record test that fails when the site is silenced: `signals` not a list, non-dict row, row fields not matching `ROW_FIELDS`, unrecognised state (row loop, and elapsed-row check), unsorted rows, and NaN/bool `threshold_hours` on an unknown row. No verifier logic changed for these.

Model: muse/muse-ember-1.1
