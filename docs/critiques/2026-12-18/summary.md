# Fleet Critic Summary — 2026-12-18

**Scope:** Slices merged since the 2026-11-20 pass that make or gate a
physical claim. These are the feedback-tracked kinetic match and its
closure-residual check (#15685, #16909), the PD-feedback-opposition audit
(#15493, #16836), the shaft-flex player metrics (#15824, #16841), the
OpenSim ground-reaction estimate (#15776, #16804) and the trunk-girdle mass
audit (#15279, #16806).

**Reviewer seat:** Bravo (Fleet Critic)

**Finding count:** 6 (1 High, 3 Medium, 2 Low)

## Headline

The strongest version of the work is a set of fail-closed receipts. Each
slice refuses missing, boolean or non-finite inputs and labels its output as
one null-space choice, not a measurement. The type discipline is good. The
weakness is what the receipts check once the types pass.

The kinetic match is the repository's mandated source of forces. It labels a
run "plausible" at **any** finite closure drift. That drift is the pose error
that a kinematic projection removed each step, so a large value means the
reported efforts did not produce the reported motion. Its tracking bands
also skip pelvis orientation entirely (columns 3:6).

The feedback-opposition audit's 0.5 cancellation threshold is mostly a
loop-gain ratio. For a single joint, `c ≈ Kp / (k + Kp)` whatever the
feedforward error is, so the rule admits reference shifts for almost any
stiff tracker.

## Finding Summary

| # | Topic | Severity |
|---|---|---|
| 1 | Kinetic match is "plausible" at any closure (projection) drift | High |
| 2 | Tracking bands skip pelvis orientation; one 0.20 rad band for all joints | Medium |
| 3 | Feedback-opposition ratio is gain-dominated in closed loop | Medium |
| 4 | Shaft-flex peaks and crossings searched past impact; work point undeclared | Medium |
| 5 | GRF chapter cites the wrong test frame; guard norm mixes N and N m | Low |
| 6 | Trunk-girdle mass audit is self-referential to de Leva | Low |

Finding 1 is flagged to the Board as High. It sits on the forces path that
AGENTS.md routes every new best match through (#15685). Add the magnitude
bound and an energy-change report before more matches are published as
plausible.

See [`weaknesses.md`](weaknesses.md) for locations, evidence, and proposed
substantiation.
