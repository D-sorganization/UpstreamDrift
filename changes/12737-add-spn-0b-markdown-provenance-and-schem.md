---
issue: 12737
summary: "Add SPN-0b Markdown provenance and schema validator with anti-silent-promotion gate"
---

Follow-up audit-fix slice: unverified Markdown citation blocks now reject
numeric estimates embedded in bullet prose (not just pipe-table rows), and a
`p. 0` locator no longer reads as page-level evidence in `_is_page_loc`.
The validator crossed the 800-LOC monolith threshold, so the generated
`docs/development/monolith_refactor_register.md` row was regenerated with
`scripts/gen_monolith_register.py --write`.

Scope-and-labelling slice: the audit now states what it does not prove. An
omitted JSON `unit` is reported as the dimensionless `ratio` assumption
(`units_assumed`, `DataExtractionAuditReport.assumed_unit_keys`, and a
`ProvenanceAssumptionWarning` at the default); the Owner Action link is tiered
into `exact_key` and the weaker `author_year`, which is never reported as an
exact-key link while the `owner_action_keys` ledger records the citation key of
every unverified block whatever its tier, so the tier is the only distinction
drawn there; and `independent_extraction_verification` is
always false, because parsed row counts and locator text are internal
consistency, not verification against the primary source. The monolith register
row was regenerated for the larger module.

Fail-closed slice for exact-head review 6484284232: `_SECTION_ANCHOR_RE` now
requires a word end after each anchor alternative (so `tablet`, `figment`,
`Sectional` and `abstraction` no longer read as concrete anchors), JSON
`access_channel` is checked against the documented five-value list on
unverified blocks with a rows-empty block required to be `not_accessed` and a
rows-bearing unverified block required to be `secondary`, and every `rows`
entry must be a non-empty object with non-empty keys. Tests now pin the
`verified_from_primary` type guard and the `rows_in` escape and self-reference
guards by matching their own refusals (previously covered only by later
fallback checks).

Spaced-compound slice: the shared compound-anchor tail now also rejects a
dash or slash with whitespace before it (`table -tennis`, `table/ tennis`,
`section / based hearsay`) on the JSON audit path, the page-locator path and
the forged-record verifier, while spaced digit identifiers (`Table -2`,
`Table - 2`) stay accepted. The monolith register row was regenerated.
