# UD-M-01: Charge the Particle Push-Out Impulse to the F1 Contact Ledger

| Field                    | Value                                                                                              |
| ------------------------ | -------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-01`                                                                                          |
| Severity                 | High                                                                                               |
| Category                 | implementation-bug                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                               |
| Independent Verification | Confirmed by independent verifier                                                                  |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V          |
| Suggested Issue Template | Bug                                                                                                |
| Suggested Labels         | `bug`, `needs-triage`                                                                              |
| Size                     | M                                                                                                  |
| Suggested Assignee       | Low-level agent                                                                                    |
| Wave                     | 1                                                                                                  |
| Depends On               | None                                                                                               |
| Related                  | `UD-M-05`                                                                                          |
| Shares Files With        | None                                                                                               |
| Owner Decision Needed    | No                                                                                                 |
| Prior Coverage           | None in the prior reviews. The exclusion is acknowledged in one test comment but never quantified. |
| Baseline Commit          | `06eb3654b6e3`                                                                                     |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Instrumented the particle push-out step. It removes inward particle velocity after the contact impulses are recorded and returns only a count, so that momentum never reaches the reported force or the club head. In a prescribed 12 m/s run it was 18 % of the recorded impulse, matching the report. In coupled whole shots it was zero at the repository's own test speed (2 m/s), but 71 % at 10 m/s and 78–143 % at 25 m/s, depending on the section and the grid, and refining the grid from 4 to 3 mm did not remove it. The existing test therefore cannot see the leak. The solver marks its club force as not for quotation, which limits misuse, but the same impulse decelerates the head in the coupled shot. The 46 % closure figure was not rerun.

## Locations

- `src/bunkershot3d/solvers/mpm/ballreach.py`
- `src/bunkershot3d/solvers/mpm/body.py` (lines 188-192, 657, 657-696, 686-696)
- `src/bunkershot3d/solvers/mpm/contact.py` (lines 213-243)
- `src/bunkershot3d/solvers/mpm/step.py` (lines 265-270, 266)
- `src/bunkershot3d/solvers/mpm/wholeshot.py` (lines 597-600)
- `tests/bunkershot3d/solvers/mpm/test_body.py` (lines 298)
- `tests/bunkershot3d/solvers/mpm/test_multibody_contact.py` (lines 227, 341-343)
- `tests/bunkershot3d/solvers/mpm/test_solver.py` (lines 425-427)

## Problem

F1 computes the force on the club (and on the ball section) from a ledger of grid-node impulses. After
advection a second mechanism, `RigidSection.push_out`, moves any particle found inside a body back to its
surface **and removes its inward normal velocity**. That velocity change is an impulse from the body on
the sand, but it is not recorded anywhere. In the repository's own F1 test scenario it is about a fifth of
the ledger; in the repository's own momentum-closure test, rerun at club-like speed, the sand gains 46 %
more momentum than the ledger accounts for.

## Evidence

`body.py:188-192` states the claim:

```python
class ContactImpulse:
    """What one step's contact projection did, as an exact momentum ledger.

    The force on the club is ``-sum_i J_i / dt`` by Newton's third law, so
    this is the whole of F1's contact wrench: there is no separate force
    model to disagree with the momentum accounting.
```

`body.py:686-696` changes particle momentum and returns only a count:

```python
        body_velocity = self.velocity_at(positions[index])
        relative = velocities[index] - body_velocity
        normal_speed = np.einsum("ij,ij->i", relative, normal[index])
        entering = normal_speed < 0.0
        relative = np.where(
            entering[:, None],
            relative - normal_speed[:, None] * normal[index],
            relative,
        )
        velocities[index] = relative + body_velocity
        return positions, velocities, count
```

The only closure test avoids the regime (`test_multibody_contact.py:341-343`, four steps of 2 µs at
2 m/s):

```python
        # A step whose pushout fired has moved particles geometrically, and
        # a geometric repair is outside the momentum budget by construction.
        assert run.max_pushed_out() == 0
```

**Reproduction 1 — the repository's closure identity, nothing patched** (`../evidence/UD-M/repro_pushout_closure.py.txt`).
Same bed, free walls and identity as `test_the_ledger_closes_against_the_sands_momentum_change`
(`Δp_sand = Σ ledger impulse + gravity impulse`), one body, three regimes:

```python
def march(velocity, n_steps, step_s):
    solver = PlaneStrainMPMSolver(material=material, cell_size_m=0.004,
                                  effective_width_m=0.03, bed_depth_m=0.02, walls=free)
    ...  # grid, settled_bed exactly as in the repository test
    club = RigidSection([[-0.05, 0.0], [-0.03, 0.0], [-0.03, 0.016], [-0.05, 0.016]],
                        velocity_m_s=velocity, friction=0.3)
    start = particles.linear_momentum_kg_m_s().copy()
    run = solver.march_bodies(particles, (club,), grid, n_steps=n_steps, time_step_s=step_s,
                              free_surface_height_m=0.0, bed_x_bounds_m=bounds)
    contact = sum(step.total_impulse_on_sand_n_s() for step in run.steps)
    gravity = np.array([0.0, -total_mass * solver.gravity_m_s2 * step_s * run.n_steps])
    residual = (run.steps[-1].linear_momentum_kg_m_s - start) - (contact + gravity)

march((2.0, -1.0), 4, 2.0e-6)       # the repository test's regime
march((2.0, -1.0), 400, 2.0e-6)
march((10.0, -5.0), 400, 2.0e-6)    # club-like speed
```

```text
v=(2.0, -1.0)  steps=4  dt=2e-06s  max pushed out per step=0
   sand momentum change      = [ 0.02631441 -0.0328166 ]
   ledger + gravity impulse  = [ 0.02631441 -0.0328166 ]
   residual (unaccounted)    = [-1.14491749e-16  1.38777878e-16]   |residual|/|ledger| = 4.303e-15
v=(2.0, -1.0)  steps=400  dt=2e-06s  max pushed out per step=0
   sand momentum change      = [ 0.62276959 -0.87594232]
   ledger + gravity impulse  = [ 0.62276959 -0.87594232]
   residual (unaccounted)    = [-2.49800181e-14  4.55191440e-15]   |residual|/|ledger| = 2.421e-14
v=(10.0, -5.0)  steps=400  dt=2e-06s  max pushed out per step=3
   sand momentum change      = [ 3.91845929 -5.36892063]
   ledger + gravity impulse  = [ 2.58798031 -3.7763175 ]
   residual (unaccounted)    = [ 1.33047898 -1.59260313]   |residual|/|ledger| = 4.559e-01
```

The ledger is exact while the backstop is silent and loses 46 % as soon as it fires — with at most
three particles repaired per step. Repeating the third march with `push_out` wrapped to sum `m·Δv`
(`../evidence/UD-M/repro_pushout_closure_attributed.py.txt`) shows that the push-out is the whole of the residual:

```text
closure residual       = [ 1.33047898 -1.59260313]
push-out sum(m dv)     = [ 1.33047898 -1.59260313]
residual - push-out    = [-9.90318938e-14  2.70894418e-14]
steps with push-out    = 275 of 400
```

**Reproduction 2 — where the missing impulse goes** (`../evidence/UD-M/repro_pushout.py.txt`). `RigidSection.push_out` is
wrapped in the script's own process to sum `m·Δv` over the particles it repairs; the case is
`test_solver.py::TestRunTrace` (40 × 16 mm section, 12 m/s, 20° attack, firm sand) through the public
`PlaneStrainMPMSolver.run`:

```python
orig = body_mod.RigidSection.push_out
def wrapped(self, positions_m, velocity_m_s):
    pos, vel, n = orig(self, positions_m, velocity_m_s)
    log.append((n, (vel - velocity_m_s).copy() if n else None, ...))
    return pos, vel, n
body_mod.RigidSection.push_out = wrapped
...
F = np.array([s.contact_force_n_per_m for s in run.steps])
ledger_on_sand = -F.sum(axis=0) * dt
push = sum((mass[:, None] * dv).sum(axis=0) for n, dv, _ in log if n)
```

```text
dx=4 mm  particles=3300  steps=365  dt=1.069e-05s  wall=5.0s
  mass attr used: mass_kg; steps with push-out: 128/365; particle-repairs total: 371; max per step: 6; max reposition: 0.035 mm (0.01 dx)
  ledger impulse on sand   [N s/m] = [  7.61538375 -17.64145015]
  push-out impulse on sand [N s/m] = [ 2.47600015 -2.43173226]   (NOT in the ledger)
  ratio |push-out| / |ledger| = 0.1806;  x: 0.3251  z: 0.1378
dx=3 mm  particles=5720  steps=426  dt=8.017e-06s  wall=9.5s
  mass attr used: mass_kg; steps with push-out: 195/426; particle-repairs total: 2179; max per step: 19; max reposition: 0.035 mm (0.01 dx)
  ledger impulse on sand   [N s/m] = [  7.33578534 -17.79072207]
  push-out impulse on sand [N s/m] = [ 2.25907775 -3.07219533]   (NOT in the ledger)
  ratio |push-out| / |ledger| = 0.1982;  x: 0.3080  z: 0.1727
```

## Why It Is Wrong

Newton's third law: any velocity change a rigid body imposes on sand is an equal and opposite impulse on
the body. Removing a particle's inward normal velocity relative to the body is exactly such a change. The
missing share does not shrink under refinement (18.1 % → 19.8 % from 4 mm to 3 mm), so it is not a
discretisation residue. The repositions themselves are tiny (0.01 dx), which is why the health check
"fewer than 5 % of particles per step" (`test_solver.py:427`) passes while a fifth of the momentum goes
missing. Refutation attempted: if the next step's grid projection recovered the impulse, the closure
identity in Reproduction 1 would still hold over 400 steps. It does not, and the residual equals the
push-out impulse to 1e-13, so nothing else (walls, damping, cap) contributes.

## Impact

- The F1 contact force under-reports the force on the club by roughly 12 % (vertical) to 25 %
  (streamwise) of the true value in the `TestRunTrace` case, and changes its direction.
- `simulate_f1_shot` decelerates the head with the ledger force alone (`wholeshot.py:597-600`:
  `velocity = head.velocity_m_s + (step_s / settings.head_mass_kg) * force`), so head-plus-sand momentum
  is not conserved in a coupled march: the head keeps momentum it has in fact given away.
  `test_whole_shot.py:298-308` checks the head's momentum change against the same ledger, so it cannot
  see this.
- The F0/F1 cross-tier agreement band is 0.25 on `|ln(F1/F0)|` (`tools/bunker_shot_gui/agreement.py:37`).
  In the 4 mm case the leak alone moves `ln F1` by 0.16 on the resultant and 0.28 on the streamwise
  component, i.e. between two-thirds of the band and more than all of it.
- `BallContactSplit` (sand arriving at the ball) is a share of ledger impulse and omits the same term.
- F1 club force is a refused quantity (`RefusedQuantity.CLUB_FORCE`), which limits the damage; the
  "exact momentum ledger" claim is repeated across the F1 modules (`body.py:13,189`, `contact.py:5,94`,
  `step.py:11`, `solver.py:18,321,648`, `ball.py:9`, `ballreach.py:7,16`) and is what the tier's
  shape-and-timing comparison rests on.

## Fix Specification

1. In `RigidSection.push_out` (`body.py:657`) add a required keyword `mass_kg` (`(n,)` particle masses per
   unit width) and return two more values for the `k` repaired particles: the impulse on the sand
   `J_push = mass_kg[index, None] * (velocities_after − velocities_before)[index]`, shape `(k, 2)`, and the
   repaired positions, shape `(k, 2)`. Return `(0, 2)` arrays when nothing is inside.
2. In `push_out_bodies` (`contact.py:213`) take the same `mass_kg`, collect the two arrays per body
   (aligned with `bodies`, like the counts) and return them.
3. In `advance_step` (`step.py:266`) pass `particles.mass_kg`, and hand the per-body arrays to
   `ledger_from_impulses` (`contact.py:246`). There, for each body: `force_n_per_m += −Σ J_push/dt`;
   `impulse_on_sand_n_s += Σ J_push`; `torque_n += plane_torque_about_y(position − reference_point_m,
−J_push/dt)`. Leave `stress_force_n_per_m` unchanged: it is the stress-and-weight part.
4. Record the push-out share separately on `BodyContact` (new field `pushout_impulse_n_s`, `(2,)`), so the
   split stays visible. `MPMRun.force_split` needs no change: its momentum-flux part is total minus stress
   and therefore picks the push-out up.
5. `BodyContact.nodes` stays the grid-node ledger. `BallContactSplit` (`ball.py`) and `ballreach.py` resolve
   sand arrival from `nodes`; either append the push-out rows to what they read, or report their share as
   "of the grid-node impulse". Do not leave them silently disagreeing with `impulse_on_sand_n_s`.
6. Rewrite the "exact momentum ledger" docstrings listed under Impact to say the ledger is grid projection
   plus push-out.
7. Update the direct callers in the tests for the new signatures: `test_body.py:298,308,315` and
   `test_multibody_contact.py:227,239,251,261,268`.
8. Do **not** relax `test_the_backstop_stays_a_backstop`, and do not "fix" this by dropping the velocity
   correction from `push_out`: that would let repaired particles re-enter the body.

## Tests to Add

- `test_the_ledger_closes_when_the_pushout_fires`: copy
  `test_the_ledger_closes_against_the_sands_momentum_change`, one body at `(10.0, -5.0)` m/s, 400 steps of
  2 µs; assert `run.max_pushed_out() > 0` and `change == pytest.approx(contact + gravity, abs=1e-9)`.
  This fails today with a residual of `[1.33, -1.59]` N·s/m.
- `test_pushout_impulse_is_reported`: assert the new per-step field sums to the instrumented `Σ m Δv`.
- `test_whole_shot_conserves_head_plus_sand_momentum`: `simulate_f1_shot` with free walls; head momentum
  loss equals sand momentum gain to 1e-6 relative.

## Acceptance Criteria

- [ ] The closure identity `Δp_sand = Σ ledger impulse + gravity impulse` holds to 1e-9 relative in all three regimes of Reproduction 1, including the one where the backstop fires.
- [ ] The push-out share is reported per step and per run.
- [ ] No docstring describes the ledger as exact while a contribution is excluded.
- [ ] Existing F1 tests pass without loosening any tolerance.

## Size and Dependencies

M. Independent. UD-M-05 (entrainment bounds) should be regenerated after this lands, because the F1
whole-shot marches they came from used the leaking force to decelerate the head.

## Reproduction Scripts

- [`repro_pushout.py.txt`](../evidence/UD-M/repro_pushout.py.txt)
- [`repro_pushout_closure.py.txt`](../evidence/UD-M/repro_pushout_closure.py.txt)
- [`repro_pushout_closure_attributed.py.txt`](../evidence/UD-M/repro_pushout_closure_attributed.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
