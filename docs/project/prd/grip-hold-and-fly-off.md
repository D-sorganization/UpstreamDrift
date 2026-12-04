# PRD: Grip Hold-On and Fly-Off

- **Status:** Proposed (Product Owner, 2026-11-30)
- **Owner intent:** Dieter, 2026-11-14, quoted on epic #15122; owner decision
  D1 recorded on #15122 (2026-11-24)
- **Epic:** #15122 (HRG-GB). Children in scope: #15129 (GB-6), #15131 (GB-7).
  Prerequisite already merged: #15136 (GB-5b offline grip-loss evaluator).
- **Roadmap row:** rank 1 in [`ROADMAP.md`](../ROADMAP.md)

## Problem

Every flagship golfer welds the hands to the club. A weld can never let go, so
the model cannot show what happens when a golfer's grip is overloaded, and the
hand loads it reports are whatever the weld needs, not what a hand could hold.
The owner asked that during the swing the hands "just clamp onto the club and
try to hold on. If the fingers can't hold on they shouldn't be welded to the
club — they should be allowed to fly off — at least in one iteration." He also
asked for "simple controllers on the fingers … just clamping the fingers to the
grip and having a force limit."

The grip spec, procedural builder and offline grip-loss evaluator have merged.
Nothing yet lets a simulated hand release the club.

## Users

- **The owner**, judging whether the golfer model behaves like a real golfer
  holding a club.
- **Researchers** using the model's hand loads, who need to know whether those
  loads are holdable.
- **Agents building later grip work** (full-body retention #13191, per-engine
  clamps), who need a stable, opt-in reference to extend.

## Scope

1. **Hold-on and fly-off in one engine (MuJoCo), opt-in.** An isolated scene
   of two hands and a free club, driven by recorded swing hand trajectories,
   where the hands clamp the club without a weld and a hand or finger patch
   releases when its breakaway condition is met.
2. **Release decided by the merged grip-loss logic.** Owner decision D1:
   force-limited per-finger release through `GripForceProvider`, validated
   first by GB-5b (#15128) on frozen inputs before the live clamp (#15129).
3. **Per-finger clamp controllers with force limits** behind a pluggable
   interface, with MuJoCo as the reference (#15131).
4. **Force values are parameters, never constants.** Clamp force, friction and
   breakaway thresholds come from the grip spec and its provider; the default
   provider reproduces today's behaviour.
5. **A per-engine feasibility note** for Drake, Pinocchio, OpenSim, Simscape and
   MyoSuite in the hands audit.

## Non-Goals

- Full-body integration of the clamp. That stays gated on #13191's fit gate
  (dynamics marker RMS ≤ 20 mm), which is never loosened.
- Changing the default attachment. The weld stays the default in every engine.
- Runtime articulated finger joints during the swing.
- Choosing physical force limits from measurement. Grip force qualification is
  deferred validation (DV-12554), not part of this PRD.
- Hand appearance and mesh realism (epic #15150).

## Acceptance Criteria

Each is a check a test or a person can run and see pass or fail.

1. **Holds under nominal load.** Replaying a recorded reference swing in the
   isolated MuJoCo scene with default parameters ends with every hand patch in
   the held state, and the club's slip relative to each hand stays below the
   configured slip threshold for the whole swing.
2. **Flies off under overload.** Replaying the same swing with the breakaway
   threshold lowered (or the load scaled up) puts at least one patch in the
   released state, and after release the club's trajectory diverges from the
   hands' (the club leaves the hands).
3. **Hysteresis.** A synthetic load that crosses the breakaway threshold and
   falls back just below it does not re-attach the patch; it re-holds only
   below the re-engage threshold.
4. **A released patch applies no force.** For every frame after release, the
   contact force from that patch to the club is zero.
5. **Agrees with the offline evaluator.** On the same frozen swing inputs, the
   live clamp releases the same patches as GB-5b predicts, at a release time
   within a stated tolerance recorded in the receipt.
6. **Per-finger force limit.** Setting one finger's force limit below its
   nominal load releases that finger only; the other fingers stay held.
7. **No hard-coded forces.** A guard test fails if a literal force,
   stiffness or threshold value appears in the clamp or controller modules;
   all such values resolve through the spec and provider.
8. **Swappable.** A second clamp controller registered by name can be selected
   from the spec without editing any caller.
9. **Weld unchanged.** With the clamp not requested, existing MuJoCo golfer
   receipt hashes and `evidence/grip_kinetics/**` receipts are byte-identical.
10. **Fails closed elsewhere.** Requesting the clamp on any engine other than
    MuJoCo raises a clear error naming the engine; it never falls back to a
    weld silently.
11. **Evidence a person can watch.** One nominal-hold run and one overload
    fly-off run each produce a receipt and a headless preview video via the
    existing grip preview path, linked from #15129.
12. **Documented.** The hands audit records the clamp's status for MuJoCo and
    the feasibility note for each other engine.

## Success Metric

The owner watches the two demo videos (nominal hold and overload) and confirms
on #15122 that the hands "hold on, and fly off when they can't" — a yes or no
recorded on the epic. Secondary: 100% of the 12 criteria above have a passing
test or a linked artifact when #15129 and #15131 close.

## Open Questions

None blocking. Decision D1 approves the release approach and the GB-5b-first
order. Whether an isolated-scene first iteration satisfies "at least in one
iteration" was left open by the 2026-11-14 panel; D1 approved the panel's
recommended items, which included it. If the owner reads D1 differently, this
PRD's scope item 1 changes and should be re-confirmed.
