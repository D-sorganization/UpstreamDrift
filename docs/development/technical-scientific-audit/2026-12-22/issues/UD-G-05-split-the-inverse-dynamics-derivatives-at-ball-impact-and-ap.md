# UD-G-05: Split the Inverse-Dynamics Derivatives at Ball Impact and Apply the Ball Force

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-05`                                                                                                            |
| Severity                 | High                                                                                                                 |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 1                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | `UD-G-09`                                                                                                            |
| Shares Files With        | `UD-G-01`, `UD-G-04`, `UD-G-06`, `UD-G-09`, `UD-G-10`                                                                |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

I repeated the test on measured data instead of an idealised step: the club-head markers of the committed driver capture (360 Hz), passed through the shipped filter and double gradient. The raw head speed is still rising just before impact (50.7 to 51.0 m/s), then drops to 41.4 and 36.4. The shipped path gives 44.1 m/s at the last pre-impact sample (−14%) and a deceleration of 416 m/s² where the head is accelerating. Splitting at impact gives 51.6 m/s and +81 m/s². On the committed captured IK trajectory, splitting alone cut the peak root residual in the last 73 ms before impact from 2,041 to 817 N, but did not reduce the post-impact peak (2,288 against 2,887 N). Some frames failed to solve in both runs, so treat those peaks as indicative. Fix note: step 3 cannot leave efforts as NaN, because `InputBundle` rejects non-finite arrays.

## Locations

- `docs/motion_pipeline/kinetic_match.md` (lines 97-106)
- `src/shared/python/motion_matching/execution/downswing.py` (lines 47-57)
- `src/shared/python/motion_matching/impact_force.py` (lines 454-482)
- `src/shared/python/motion_matching/kinetic_match.py` (lines 345, 403-407)
- `src/shared/python/motion_matching/multi_engine_torque_allocator.py` (lines 783)
- `src/shared/python/motion_matching/same_input/reference.py` (lines 425-440)
- `tests/fixtures/club_face/provenance.json`

## Problem

The default kinetic match low-passes the whole swing with a zero-phase filter and then differentiates twice, straight through ball impact. The capture contains a real velocity step at impact (the club head loses about 14 m/s in under a millisecond). A zero-phase filter is non-causal: it spreads that step symmetrically, so half of the speed loss is applied before the ball is touched. The path also applies no ball force, so the deceleration that remains is charged to the golfer's joints and to the root residual. The forward-dynamics tracker in the same slice already splits its reference rates at impact and applies a ball-force plan; the inverse-dynamics path does neither.

## Evidence

```python
# kinetic_match.py:403–407
    q = condition(bundle.reference_q, times, settings.cutoff_hz)
    gap = _close_poses(closer, q)
    q = q[:, perm]
    v = np.gradient(q, times, axis=0)
    a = np.gradient(v, times, axis=0)
```

```python
# execution/downswing.py:55–57
    rate = 1.0 / float(np.mean(np.diff(times)))
    b, a = butter(4, cutoff_hz / (0.5 * rate))
    return np.asarray(filtfilt(b, a, q_ref, axis=0, padlen=min(60, len(q_ref) - 1)))
```

The word "impact" appears in the default path only as a pass-through receipt field (`kinetic_match.py:345`: `"impact_time_s": bundle.provenance.get("impact_time_s")`). The split that the tracker uses exists at `impact_force.py:454–482` (`reference_rates(times, reference, split_time_s)`: "differentiated separately, so the velocity step at impact is not smeared into an acceleration spike").

Reproduction with the real `condition()`, a 500 Hz series and the capture's own impact speeds from `tests/fixtures/club_face/provenance.json` (51.32 m/s before, 36.96 m/s after):

```python
"""UD-G repro H: what execution.downswing.condition() (the kinetic-match low-pass) does.

(1) effective -3 dB cutoff of filtfilt(butter(4, fc)) vs the nominal cutoff_hz;
(2) the zero-phase filter + double np.gradient applied across ball impact, on a
    clubhead-path coordinate whose speed drops by the captured amount at impact
    (tests/fixtures/club_face/provenance.json: 51.32 -> 36.96 m/s)."""
import numpy as np
from scipy.signal import butter, freqz
from src.shared.python.motion_matching.execution.downswing import condition

# ---- (1) effective cutoff -------------------------------------------------
for rate in (500.0, 360.0, 1000.0):
    fc = 20.0
    b, a = butter(4, fc / (0.5 * rate))
    f = np.linspace(0.1, 60.0, 600000)
    _, h = freqz(b, a, worN=f, fs=rate)
    mag_dual = np.abs(h) ** 2                       # filtfilt squares the magnitude
    f3 = f[np.argmin(np.abs(mag_dual - 1 / np.sqrt(2)))]
    print(f"rate {rate:6.0f} Hz: nominal {fc} Hz | |H| of condition() at 20 Hz = {np.interp(20, f, mag_dual):.3f} "
          f"(-{-20*np.log10(np.interp(20, f, mag_dual)):.2f} dB) | effective -3 dB cutoff = {f3:.2f} Hz")
print("analytic correction (sqrt(2)-1)^(1/8) =", round((np.sqrt(2) - 1) ** 0.125, 4))

# ---- (2) impact smear -----------------------------------------------------
dt = 0.002
t = np.arange(0, 0.6, dt)
t_imp = 0.300
v_pre, v_post = 51.32, 36.96
x = np.where(t < t_imp, v_pre * (t - t_imp), v_post * (t - t_imp))   # clubhead path coordinate (m)
xf = condition(x[:, None], t, 20.0)[:, 0]
v = np.gradient(xf, t); acc = np.gradient(v, t)
k = int(round(t_imp / dt))
print(f"\ntrue speed just before impact {v_pre} m/s; filtered+differentiated speed:")
for ms in (-40, -20, -10, -4, 0, 10):
    j = k + int(ms / (dt * 1e3))
    print(f"  t_impact {ms:+4d} ms: v = {v[j]:6.2f} m/s (error {v[j] - (v_pre if ms < 0 else v_post):+6.2f}), a = {acc[j]:8.1f} m/s^2")
pre = t < t_imp
print("fraction of the 14.36 m/s impact speed loss already applied BEFORE impact:",
      round(float((v_pre - v[k]) / (v_pre - v_post)), 3))
print("peak fictitious deceleration:", round(float(-acc.min()), 1), "m/s^2 ->",
      round(float(-acc.min()) * 0.2, 1), "N on a 0.2 kg head (true pre-impact value: 0)")
first = t[np.argmax(np.abs(acc) > 10.0)]
print("first sample with |a| > 10 m/s^2:", round((first - t_imp) * 1e3, 1), "ms relative to impact")
```

Output:

```text
rate    500 Hz: nominal 20.0 Hz | |H| of condition() at 20 Hz = 0.500 (-6.02 dB) | effective -3 dB cutoff = 17.93 Hz
rate    360 Hz: nominal 20.0 Hz | |H| of condition() at 20 Hz = 0.500 (-6.02 dB) | effective -3 dB cutoff = 17.95 Hz
rate   1000 Hz: nominal 20.0 Hz | |H| of condition() at 20 Hz = 0.500 (-6.02 dB) | effective -3 dB cutoff = 17.92 Hz
analytic correction (sqrt(2)-1)^(1/8) = 0.8957
true speed just before impact 51.32 m/s; filtered+differentiated speed:
  t_impact  -40 ms: v =  51.37 m/s (error  +0.05), a =     62.3 m/s^2
  t_impact  -20 ms: v =  52.05 m/s (error  +0.73), a =   -110.8 m/s^2
  t_impact  -10 ms: v =  49.43 m/s (error  -1.89), a =   -418.6 m/s^2
  t_impact   -4 ms: v =  46.45 m/s (error  -4.87), a =   -555.4 m/s^2
  t_impact   +0 ms: v =  44.14 m/s (error  +7.18), a =   -584.9 m/s^2
  t_impact  +10 ms: v =  38.85 m/s (error  +1.89), a =   -418.6 m/s^2
fraction of the 14.36 m/s impact speed loss already applied BEFORE impact: 0.5
peak fictitious deceleration: 584.9 m/s^2 -> 117.0 N on a 0.2 kg head (true pre-impact value: 0)
first sample with |a| > 10 m/s^2: -70.0 ms relative to impact
```

The filtered and differentiated club speed at the impact sample is 44.1 m/s against a true 51.3 m/s (−14%). A fictitious deceleration reaches 585 m/s², starts 70 ms before impact, and is worth 117 N on a 0.2 kg head where the true pre-impact value is zero.

Refutation attempts: checked whether the bundle's reference is already split or already filtered upstream (the function receives `bundle.reference_q` and filters it itself); checked whether `settings.cutoff_hz` may be `None` to disable filtering (it may, but the committed setting is 20 Hz and the double `np.gradient` across the step remains); checked whether the allocator receives an external ball wrench (`FrameInputs` has no such field).

## Why It Is Wrong

Inverse dynamics solves `M a + b = Σ(applied forces)`. Through impact the dominant applied force on the club is the ball's, of the order of kilonewtons for about half a millisecond. Omitting it while keeping the measured deceleration attributes the ball's impulse to the wrists, shoulders and trunk. Filtering across a true discontinuity is a known hazard in impact biomechanics: the acceleration before the event is contaminated over a window of roughly one filter period. At 20 Hz that is the last 50 to 70 ms of the downswing, the part of the swing where peak joint torques and peak grip force occur, which are the two quantities the verdict gates.

## Impact

Peak joint torque, peak grip force and the root residual near impact are all biased by a load that is not there. The documentation attributes the remaining implausibility of the current best match to "the root residual: 40 to 270 N through impact and about 1.3 kN just after it … support the matched motion asks of the feet that the contact model cannot give" (`docs/motion_pipeline/kinetic_match.md:103–107`). This finding shows a second cause with the same signature that the document does not consider. How much of the 1.3 kN it explains could not be measured here, because no committed bundle passes the closure projection.

## Fix Specification

1. In `kinetic_match()`, read the impact time from the bundle with the helper the tracked method uses (`same_input.reference.bundle_impact_plan(bundle)`, `same_input/reference.py:425–440`), falling back to `bundle.provenance.get("impact_time_s")`.
2. When an impact time lies inside the record:
   1. Filter the pre-impact and post-impact segments separately. Add an optional `split_time_s` argument to `execution/downswing.py::condition`; apply `filtfilt` to each segment with `padlen=min(60, len(segment) - 1)`; if a segment is too short for the filter, leave that segment unfiltered and record `impact_filter: "segment_unfiltered"` in the receipt.
   2. Replace the two `np.gradient` calls with `impact_force.reference_rates(times, q, split_time_s)`, which already differentiates the two sides separately.
3. Apply the ball force. Add an optional external generalised force per frame to the allocation path: compute `J_headᵀ F_ball` from the bundle's ball-force plan and subtract it from `tau_rnea` before `allocate_contact_frame` (`multi_engine_torque_allocator.py:783`). If the bundle has no ball plan, do not synthesise one: mark the frames inside the contact interval as `impact_excluded`, leave their efforts NaN, and exclude them from the peaks.
4. Add `impact_handling` to the receipt with the split time, the number of excluded frames and whether a ball force was applied.
5. When no impact time is available, keep the current behaviour and add `impact_handling: "none: no impact time in bundle"`, so the reader knows the peaks near impact are untrusted.
6. Update `docs/motion_pipeline/kinetic_match.md` ("Inverse Dynamics Allocation", "Known Limits") and the design-manual chapter.
7. Do **not** raise the cutoff or widen the plausibility limits to hide the spike, and do not interpolate efforts across the excluded frames.

## Tests to Add

- Unit test of `condition(..., split_time_s=...)`: a series with a pure velocity step at `t_impact`; assert that the differentiated velocity one sample before impact is within 0.5% of the true pre-impact velocity and the acceleration before impact is under 1 m/s². The current code gives −4.87 m/s and −555 m/s² at −4 ms.
- Stub-harness test of `kinetic_match()` with `impact_time_s` in the provenance: assert `v` and `a` passed to the injected allocator are the split derivatives (compare to `reference_rates`).
- Test that a bundle without a ball plan yields NaN efforts and `impact_excluded` on the contact frames, and that the peaks ignore them.

## Acceptance Criteria

- [ ] `repro_H_filter_cutoff_and_impact.py`, pointed at the split path, shows a pre-impact speed error under 0.5% and no pre-impact acceleration above 10 m/s².
- [ ] The receipt states how impact was handled.
- [ ] The default path either applies the bundle's ball force or excludes the contact frames.
- [ ] The design-manual chapter and `kinetic_match.md` describe the split.

## Size and Dependencies

M. Independent of the other findings. UD-G-09 (cutoff correction) changes the same function; do UD-G-05 first.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
