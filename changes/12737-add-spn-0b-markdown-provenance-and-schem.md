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

