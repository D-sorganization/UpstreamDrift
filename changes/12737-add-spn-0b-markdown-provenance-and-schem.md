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

