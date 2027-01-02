---
issue: 17754
summary: "Coordinate 3D Ribbon Focus With Editable Marker Links and a Shared Floor"
branch: "codex/17754-linked-ribbon"
---

Restore the shared floor setting and edited-link propagation lost in merge
`6d7a2d6d4c`, retaining the shared interpolated pose and recorded measurements.
All four floor controls use the same choice; reset and clip replacement restore
the defaults. Paired views, fixed planes and position sheets use edited links.

Restore all five original integration tests verbatim from `f8f58a2d`, with two
additional regressions covering every floor control and pinned fixed planes.
TDD reproduced four failures before implementation; all 279 focused frontend
tests now pass. TypeScript, scoped ESLint and design-manual governance pass.
Headless browser checks cover 1280 px and 390 × 844 px before and after the repair;
screenshots and results are in `docs/motion_capture/evidence/17755/`. These use a
synthetic three-frame fixture and do not qualify measured motion or physics.

Keep PR #17755 draft. Independent exact-head review is the next step; no arming,
merge or self-review is authorized.
