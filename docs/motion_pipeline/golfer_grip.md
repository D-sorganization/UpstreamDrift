# Golfer Grip Posterior in the Pipeline

One grip solver serves the repository:
`motion_matching.grip_posterior` (#18296). It fits a constant lead-hand to
club transform across swings. This page covers how the ground-support pipeline
consumes it and the held-out trail pivot gate (#18292). Synthetic evidence
only; no physical validation has been run.

## Frames

The hand frame is the follower frame of the spec's lead wrist joint. The club
grip frame has the club body's axes with its origin at the wrist point, so the
joint's `child_to_follower` rotation is the transpose of `hand_to_club`. Do not
use the club body origin: it is about a metre from the wrist and ties rotation
to the 5 mm translation prior.

## Fit and Apply

1. Build `SwingGripObservation` items in those frames, in SI units. Keep
   captured data local.
2. Fit with `fit_grip_posterior(swings, prior=lead_grip_prior(spec))`.
3. `save_grip_view(posterior_for_route(posterior, route), path)`.
4. Run the pipeline with `--grip-posterior path`.

`pipeline.grip_posterior_stage` replaces only the lead wrist rotation and keeps
`subject.grip_rotation_deg` consistent when the spec records it. The applied
spec carries `grip_posterior` with the parent hash, verification status and
`evidence: inferred`, and the wrists are then bounded as for any fitted grip.
Without the flag the committed spec is read unchanged. The applied spec is
marked `unqualified`: its upper body no longer matches the qualified base.

It rejects a posterior that failed its address or reference checks, a wrist
point moved more than 5 mm, left-handed specs, configured grips
(`subject.grip_config`), and `--anthropometric` or `--recalibrate-upper`, which
rebuild the arm joints. An `unverified_no_reference` posterior is accepted and
recorded as such: constant frame errors inside the address gates remain
undetectable without a marked reference.

## Trail Pivot Gate

`select_trail_pivot` takes the rigid trail-hand posterior, unseen marked swings
and a predeclared pivot per frame about the shaft. The club frame origin of
those observations must lie on the shaft with +y down it. The pivot moves the
off-axis wrist point as well as the orientation. Every swing must stay within
the pivot bound, point budget and wrist envelope (roll stops plus a
cock/flexion ellipse, a modelling hypothesis) and reduce the marked rotation
error. No pipeline stage applies a pivot: the trail closure stays rigid.

## Not Carried Over

The earlier draft solver on this branch (commit `e6c3bbfc`) also had per-swing
face-bias offsets, coupled wrist hard stops inside the fit, multi-start and a
phase-distance and shaft-angle audit. None is in the posterior. The envelope
inside the fit waits for one canonical wrist range table (#18297).

## Evidence

```bash
python3 -m pytest tests/unit/motion_matching/test_grip_posterior.py \
  tests/unit/motion_matching/test_grip_posterior_pivot.py \
  tests/unit/motion_matching/pipeline/test_grip_posterior_stage.py
```

Grip, roll, face angle, pivot and per-hand loads remain inferred. Only the net
club wrench is defensible. No full pipeline run on a capture was made, and no
inverse or forward dynamics accuracy claim follows.
