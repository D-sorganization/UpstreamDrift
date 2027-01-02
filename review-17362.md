## Independent Exact-Head Acceptance Review (cursor / `grok-4.7`)
- Commit: `e612898d7711bc700057fe1b04385080508247d0`
- Pass: 2
- Verdict: PASS

Reviewer lane `cursor` (`grok-4.7`), posting as `d-sorggeneralagent[bot]`.

**Independence:** `gh api user` returned HTTP 403 (fleet App wrapper). PR author is `d-sorggeminiagent[bot]`; both commits are authored by `d-sorgcodexagent[bot]` (`Model: agy/gemini-4-neon-high` then `Model: muse/muse-ember-1.1`). This lane did not author or push the head. No `provider_conflict`.

**Pass 2 scope:** Pass 1 at `fc049cb988ba0a8bed095133bc7edf853dcb1bfc` was FIX-NEEDED for named gate `Verify SPEC.md freshness`. This head adds `changes/17362-guard-qt-canvas-mid-draw-deletion.md`. Live check `Verify SPEC.md freshness` is SUCCESS on `e612898d7711bc700057fe1b04385080508247d0`. Head was re-read immediately before this review and was unchanged.

### Evidence reviewed
- Crash reproduction: `tests/unit/helpers/test_headless_gui_teardown.py::test_idle_draw_and_paint_survive_mid_draw_cpp_deletion` forces cyclic-GC / `sip.delete` during `figure.draw()`. With the PR helper+canvas code, the test PASSED locally (19 related tests passed, offscreen Qt). With base `810ee3bf49aa0607c3644c806a6cd0179af8dc8d` versions of `tests/helpers/headless_gui_teardown.py` and `src/shared/python/plotting/mpl_canvas.py` restored under the new tests, that test FAILED with the live traceback `RuntimeError: wrapped C/C++ object of type FigureCanvasQTAgg has been deleted` from `matplotlib.backends.backend_qt._draw_idle` -> `self.draw()`. `test_headless_teardown_stops_embedded_mplcanvas_animation[True]` and `test_close_event_and_post_close_draws_are_safe` also FAILED without the fix and PASSED with it.
- CI Standard on this SHA: `unit-test-gate (1/3)`, `(2/3)`, `(3/3)` SUCCESS; no `FigureCanvasQTAgg has been deleted` in those logs. `quality-gate` SUCCESS. `code-quality` SUCCESS.

Pass 1 named-gate blocker is cleared. No remaining blocking defects found.

Next step: independent exact-head review.
