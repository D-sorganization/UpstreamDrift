# UD-G-07: Give Counterfactual Rollouts a Ground and a Baseline Replay Control

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-07`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | scientific-accuracy                                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                                                 |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | L                                                                                                                    |
| Suggested Assignee       | Senior agent or interactive session                                                                                  |
| Wave                     | 2                                                                                                                    |
| Depends On               | `UD-G-02`, `UD-G-03`                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-D-05`, `UD-E-01`                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The missing ground and baseline are real, and no other layer adds contact. I completed the full rollout the finding could not run, using the committed dynamics record from a closure-projected start. An intervention that changes nothing reported a `divergence_rms` of 0.14–0.45 after 21 ms and 0.40–1.70 after 42 ms, and two of four starts failed numerically by 87 ms. Clamping torques to 50 N m changed the motion by 0.0004 against a reported 0.1405. Two corrections. The divergence is not mainly whole-body free fall: the pelvis moved only 1–8 cm, and the error is open-loop blow-up of the now unloaded joints. The reach is also narrower: the REST routes always return 409 because no production code sets the active session, and the viewer's fork button needs a torque-bearing candidate that no repository writer produces. Hence Medium until that path is connected.

## Locations

- `src/api/services/simulation_service.py`
- `src/engines/physics_engines/pinocchio/python/force_adapter.py` (lines 138-150)
- `src/shared/python/loop_nullspace/provider.py` (lines 109-125)
- `src/shared/python/motion_matching/counterfactual.py` (lines 389-400)
- `src/shared/python/motion_matching/counterfactual_provider.py` (lines 66-90, 70)

## Problem

A counterfactual rollout forks a matched swing at a frame, alters the joint torques and integrates forward. The dynamics it integrates come from a provider that exposes the mass matrix, the bias forces and the hand-on-club closure, and nothing else. There is no ground contact. The full-body model has a free floating root, so in this model the golfer is in free fall from the first step. The rollout's headline number, `divergence_rms`, is the RMS difference between the counterfactual positions and the matched positions, with no control run that replays the unaltered torques through the same model. The divergence of any intervention is therefore dominated by the fall of the whole body, and an intervention that changes nothing would still report a large divergence.

## Evidence

```python
# counterfactual.py:396–400
    if is_constrained_provider(provider):
        return constrained_acceleration_at(provider, q, v, tau)[0]
    mass = np.asarray(provider.mass_matrix(q), dtype=np.float64)
    bias = np.asarray(provider.bias_forces(q, v), dtype=np.float64)
    return np.asarray(np.linalg.solve(mass, tau - bias))
```

```python
# counterfactual.py:624
    divergence_rms = float(np.sqrt(np.mean((q_cf - base_q) ** 2)))
```

The provider is `AdapterConstrainedProvider(PinocchioForceAdapter(spec))` (`counterfactual_provider.py:70`, `87`), whose surface is `mass_matrix`, `bias_forces`, `closure_jacobian`, `closure_drift` (`src/shared/python/loop_nullspace/provider.py:109–125`). `session.external_forces` is not read anywhere in `counterfactual.py`.

Reproduction: the same provider the counterfactual module builds, and the module's own `_forward_acceleration`, at the committed driver address pose at rest:

```python
"""UD-G repro F2: the dynamics model a counterfactual rollout integrates has no ground.

Uses exactly what counterfactual_provider.resolve_session_dynamics builds
(AdapterConstrainedProvider over PinocchioForceAdapter) and the module's own
_forward_acceleration, at the committed driver address pose, at rest.
"""
import json
from pathlib import Path
import numpy as np
from src.engines.physics_engines.pinocchio.python.force_adapter import PinocchioForceAdapter
from src.shared.python.loop_nullspace.provider import AdapterConstrainedProvider
from src.shared.python.motion_matching.counterfactual import _forward_acceleration

fx = Path("<checkouts>/UpstreamDrift/tests/fixtures/club_face")
raw = (fx / "spec_driver.json").read_bytes()
spec = json.loads(raw)
adapter = PinocchioForceAdapter(raw)
names = list(adapter.coordinate_order)
provider = AdapterConstrainedProvider(adapter)
data = np.load(fx / "swing_q_driver.npz", allow_pickle=False)
key = "q" if "q" in data.files else data.files[0]
src_names = list(spec["coordinate_order"])
q0 = np.asarray(data[key], dtype=float)[0]
q = q0[[src_names.index(n) for n in names]] if q0.size == len(names) else np.zeros(len(names))
v = np.zeros_like(q)
mass, bias = adapter.compute_mass_and_bias(q, v)
print("spec has a ground block:", "ground" in spec, "| contact spheres:", len(adapter.compute_contact_jacobian(q)) // 3 if hasattr(adapter, "compute_contact_jacobian") else "n/a")
for label, tau in (("zero torque", np.zeros_like(q)),
                   ("gravity-compensating joint torques (root rows zero)", np.r_[np.zeros(6), bias[6:]])):
    try:
        a = _forward_acceleration(provider, q, v, tau)
        d = dict(zip(names, a))
        print(f"{label}: root acceleration X,Y,Z = "
              f"{[round(float(d[k]), 3) for k in ('TranslationInputX', 'TranslationInputY', 'TranslationInputZ')]} m/s^2"
              f" | max |joint accel| = {float(np.abs(a[6:]).max()):.3f} rad/s^2")
    except Exception as exc:
        print(label, "->", type(exc).__name__, exc)
print("fall of the pelvis over a 0.30 s window at that acceleration: 0.5*9.81*0.3^2 =", round(0.5 * 9.81 * 0.09, 3), "m")
```

Output (the first line's "ground block" test looked for a top-level key; the specification keeps it under `contact/ground`, so that `False` is an artefact of the script, and the adapter does expose six contact spheres):

```text
spec has a ground block: False | contact spheres: 6
zero torque: root acceleration X,Y,Z = [0.0, 0.0, -9.807] m/s^2 | max |joint accel| = 0.000 rad/s^2
gravity-compensating joint torques (root rows zero): root acceleration X,Y,Z = [7.219, -0.141, -19.328] m/s^2 | max |joint accel| = 449.304 rad/s^2
fall of the pelvis over a 0.30 s window at that acceleration: 0.5*9.81*0.3^2 = 0.441 m
```

With zero torque the root accelerates at (0, 0, −9.807) m/s² with zero joint acceleration: pure free fall. With the joint torques that would hold the pose still if the ground supported the feet, the model produces 449 rad/s² at the joints and 19 m/s² at the root, because nothing reacts against the feet. Over a 0.30 s rollout window free fall alone moves the pelvis 0.44 m.

A full rollout could not be run: no committed pose satisfies the closure, and the all-zero pose raises `FloatingPointError` in the constrained solve (`../evidence/UD-G/repro_F_counterfactual_no_ground.py.txt`). The rollout and the divergence metric are therefore confirmed by reading only.

Refutation attempts: looked for a ground or contact term in `AdapterConstrainedProvider`, in `constrained_acceleration_at` and in the Pinocchio adapter's `compute_mass_and_bias` (`crba` plus `nonLinearEffects` minus the shaft spring; no contact); looked for a baseline rollout in `create_counterfactual_rollout` and `_evaluate_constraints` (none; `base_q` is the stored matched trajectory).

## Why It Is Wrong

A counterfactual answers "what changes if this torque changes, all else equal". All else includes the ground reaction, which in a golf swing is of the order of body weight and more. Removing it is a second, much larger intervention applied silently to every counterfactual. Separately, a forward rollout of even the unaltered torques will not reproduce the matched trajectory (open-loop replay of a standing body is unstable; `same_input/scoring.py:3–6` states growth rates near +30 1/s). Without a baseline replay through the same model, the reported divergence cannot be attributed to the intervention.

## Impact

The REST path (`src/api/services/simulation_service.py:1167–1178`, `src/api/routes/analysis.py:247`) and the viewer's force inspection return counterfactual trajectories and a `divergence_rms` that mostly measure free fall and open-loop drift. Comparisons between strategies (zero torque, clamped, custom) differ by small amounts on top of a large common artefact. `SPEC.md` section 4 is careful that ZTCF and ZVCF are exact only at a fixed state and "not additive over integrated trajectories"; the rollout API presents integrated trajectories without the corresponding caveat.

## Fix Specification

1. Decide the ground model for counterfactual rollouts and state it in the result. Two acceptable options:
   1. **Replay the recorded ground reaction** as a prescribed external force when `session.external_forces` is present: add `J_groundᵀ f_ground(t)` to the generalised load in `_integrate_dynamics`. This holds the ground reaction fixed, which is a stated assumption, not physics; label it `ground_model: "recorded_reaction_replayed"`.
   2. **Integrate with the engine's contact model** by building the plant through `same_input.plant.VectorPlant`, which the tracked kinetic match already uses, instead of the bare mass/bias provider; label it `ground_model: "engine_contact"`.
2. If neither is available for a session, refuse the rollout with a `ValueError` naming the missing ground model. Do not fall back to the ground-free model. If the owner wants a ground-free mode kept for unit tests, make it an explicit `ground_model="none"` argument and write that value into the result.
3. Add a baseline control to `create_counterfactual_rollout`: integrate the unaltered `base_tau` from the same fork state through the same model, giving `q_base_replay`. Report three numbers: `replay_drift_rms = rms(q_base_replay − base_q)`, `divergence_rms = rms(q_cf − q_base_replay)` (the effect of the intervention), and the current quantity renamed `divergence_from_match_rms`.
4. Report positions and angles separately. The state mixes metres (root translation) and radians; add `divergence_translation_rms_m` and `divergence_angle_rms_rad` and deprecate the mixed scalar.
5. Add `ground_model`, `replay_drift_rms` and the units to the fork payload in `simulation_service.py` and to the viewer panel.
6. Add a paragraph to the counterfactual section of the design manual stating that integrated counterfactuals are model rollouts, that ZTCF/ZVCF additivity holds only at a fixed state (SPEC section 4), and which ground model was used.
7. Do **not** keep `divergence_rms` meaning "distance from the matched trajectory" under the same name.

## Tests to Add

- Unit test with a small floating-base stub provider: a custom strategy whose override equals the baseline torques must give `divergence_rms == 0` to round-off (it measures against the replay).
- Unit test: a session with no ground model raises, unless `ground_model="none"` is passed, in which case the result carries that label.
- Integration test (skipped without Pinocchio): zero-torque acceleration at the address pose with `ground_model="none"` equals gravity on the root, as in the reproduction; with the engine contact model the root vertical acceleration is above −9.81 m/s² (the ground pushes back).

## Acceptance Criteria

- [ ] A no-op counterfactual reports zero `divergence_rms`.
- [ ] Every rollout result names its ground model.
- [ ] No rollout integrates a free-floating body without ground unless explicitly requested and labelled.
- [ ] Translation and angle divergence are reported in their own units.

## Size and Dependencies

L. Depends on UD-G-02 and UD-G-03 for trustworthy session inputs (correct `v` and `tau` columns, correct acceptance). Option 1.2 reuses `same_input/plant.py`.

## Reproduction Scripts

- [`repro_F_counterfactual_no_ground.py.txt`](../evidence/UD-G/repro_F_counterfactual_no_ground.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
