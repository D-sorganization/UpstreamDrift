---
issue: 17242
summary: "Add positive spine locator grammar with length cap (slice of #17242 findings 1-2)"
next_step: "Wire parse_locator into the #16874 validator when it lands, then add the section 6 missing-guard test"
branch: "feat/upstreamdrift-17242-slice-12240713"
paths: "src/shared/python/spine/locator_grammar.py,src/shared/python/spine/__init__.py,tests/shared/python/spine/test_locator_grammar_17242.py"
---

Branch feat/upstreamdrift-17242-slice-12240713. Validation: pytest on the new test file plus test_levels passes; ruff check/format clean. Blockers: none for this slice; validator wiring waits on draft PR #16874.
