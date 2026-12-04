# UpstreamDrift Product Roadmap

Maintained by the fleet Product Owner role. Refreshed 2026-11-30 from GitHub
issues and pull requests, [`CHARTER.md`](CHARTER.md) and [`STATUS.md`](STATUS.md).
Goal: premier golf swing modeling — a golfer model whose hands, body, club and
ball behave credibly enough that its forces and counterfactuals can be trusted.

The ranking follows the owner's standing directive (grip modeling is the top
UpstreamDrift priority, epic #15122) and the latest board focus. This file does
not change priorities; it records them with evidence and the next measurable
step. The charter's feature table covers only parked external-validation work,
so executable initiatives below are evidenced by issues and pull requests.

## Ranked Initiatives

1. **Grip hold-on and fly-off (non-weld swing grip).**
   - Evidence: epic #15122; owner decision D1 (2026-11-24) on #15122; GB-1
     #15133, GB-2/3 #15137 and GB-5b #15136 merged; GB-4 #15126 closed; GB-5
     PR #15893 open; GB-6 #15129 and GB-7 #15131 not started.
   - Next measurable step: an isolated MuJoCo two-hands-plus-club run where the
     club holds under nominal load and flies out under overload, with a receipt
     and a video (#15129).
   - PRD: [Grip Hold-On and Fly-Off](prd/grip-hold-and-fly-off.md).
2. **Realistic hand on the club.**
   - Evidence: epic #15150 (parallel hand backends); compression children
     #15179–#15186; default-model migration #15648.
   - Next measurable step: skinned human hands are the default in every engine
     emitter and the deprecated-model ratchet (#15652) passes.
3. **Closed-loop wrist grip and force audit.**
   - Evidence: epic #16082; merged slices #16084, #16090, #16094, #16099.
   - Next measurable step: remaining #16082 children merged with the
     five-keyframe QC gate passing on the reference swing.
4. **Swing playback and report packages.**
   - Evidence: epics #15660 and #15725.
   - Next measurable step: a default report package renders headless for one
     reference swing with every chart and phase still present.
5. **Cross-engine parity.**
   - Evidence: epics #15794, #15793 and #13789.
   - Next measurable step: the parity matrix shows each engine's status against
     MuJoCo for the reference swing, with every gap tied to an open issue.
6. **Impact and ball flight realism.**
   - Evidence: epics #15805 and #14556; impact work #16085.
   - Next measurable step: verified launch conditions from swept face-ball
     contact reported for the reference swing.
7. **External validation (parked).**
   - Evidence: the charter feature table (15 deferred-validation records); all
     Board decisions pending per STATUS.md.
   - Next measurable step: a Board decision recorded on any one parked record.

## How to Read This

- Rank 1 is the only row with a PRD this week. Lower rows get a PRD when they
  reach the top or when the owner asks.
- "Next measurable step" is a single observable outcome, not a plan. Design
  belongs to the chief architect.
- Merged software never counts as external validation; rank 7 stays parked
  until its Board decisions land.
