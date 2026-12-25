---
issue: 17302
summary: "test(hand-backends): pin the club_under_hand grip_taper contract-error types and wording"
---

Handoff

- Branch: `hitman/ud-17302`; closes #17302.
- Change: tests only. Six refusal cases (bool, str, list, NaN, +inf, -inf) in
  `tests/unit/model_appearance/hand_backends/test_preview_grip_shape_15185.py`.
- Validation: module green (16 passed); replacing either guard's `raise` with
  `pass` fails three of the new cases.
- Next step: independent review and merge.
