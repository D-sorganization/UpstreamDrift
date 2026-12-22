# UD-L-01: Fix `ParametricBuilder` Humanoid Mass, Centres of Mass, Hinge Axes and Joint Limits

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-01`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | `UD-L-04`, `UD-L-13`                                                                                      |
| Related                  | None                                                                                                      |
| Shares Files With        | `UD-L-13`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none (related residual #8888)                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Built a 1.80 m, 80 kg model with the library's `quick_urdf`. It weighs 85.30 kg (+6.6 %). Every inertial and visual origin is zero, so the thigh's centre of mass sits on the hip axis. With hips at y = ±0.18 m, bending the knee 90° moves the foot 0.40 m sideways, because knee and elbow turn about x. 29 of 33 joints get ±π limits; 6 of those were declared ±π, so 23 lose declared limits. The import of the shared anthropometry table fails, so the fallback ratios are always used. **Severity lowered:** the builder is reached only from the CLI, the library function and a REST adapter that `src/api` never mounts. No launcher tile or in-repo dynamics uses it. **Fix note:** the [0.98, 1.02] guard in step 2 rejects today's fallback ratios (sum 1.066), so replace the table first; the shared table sums to 0.998.

## Locations

- `AGENTS.md`
- `src/shared/python/model_generation/builders/parametric_builder.py` (lines 233-239, 294-299)
- `src/shared/python/model_generation/builders/urdf_writer.py`
- `src/shared/python/model_generation/core/composite_joints.py`
- `tests/unit/tools/model_generation/test_integration_roundtrip.py` (lines 356-359)

## Problem

`ParametricBuilder.add_humanoid_segments()` is what `quick_urdf()`, `quick_build()`, the model-generation REST
endpoint and the CLI use to make a humanoid. The model it emits is not a usable rigid-body human:

1. Total mass is 85.30 kg for an 80 kg request (+6.6 %); `gender_factor` has no effect.
2. Every link's centre of mass is at its proximal joint origin and its visual/collision shape is centred on that
   joint, although the child joint is a full segment length away.
3. Knee and elbow hinges rotate about the model's anteroposterior axis, so "flexion" swings the shank and forearm
   sideways in the frontal plane.
4. Every multi-DOF joint (lumbar, neck, shoulder, hip, wrist, ankle) is emitted with ±π limits and 1000 N·m effort
   regardless of the limits declared in the builder.

## Evidence

`parametric_builder.py:233-239` — no inertial origin, no visual origin:

```python
        link = Link(
            name=name,
            inertia=inertia,
            visual_geometry=geometry,
            visual_material=material or self._config.default_material,
            collision_geometry=geometry if self._config.generate_collision else None,
        )
```

`parametric_builder.py:294-299` — limits are dropped for every non-revolute joint:

```python
        limits = None
        if spec.limits and spec.joint_type == JointType.REVOLUTE:
            limits = JointLimits(
                lower=spec.limits[0],
                upper=spec.limits[1],
            )
```

Fallback mass ratios (`:386` pelvis 0.112, `:399` lumbar 0.139, `:416` thorax 0.216, `:450` neck 0.024, `:467`
head 0.069, `:525` upper_arm 0.027, `:542` forearm 0.016, `:560` hand 0.006, `:606` thigh 0.142, `:623` shin 0.043,
`:641` foot 0.014) sum to 1.056 before the shoulder links are added.

Reproduction (`../evidence/UD-L/param_builder.py.txt`):

```python
import re, numpy as np, pinocchio as pin
from src.shared.python.model_generation.builders.parametric_builder import ParametricBuilder
for gf in (0.0, 1.0):
    b = ParametricBuilder("h"); b.set_parameters(height_m=1.80, mass_kg=80.0, gender_factor=gf)
    b.add_humanoid_segments(); res = b.build(); xml = res.urdf_xml
    masses = [float(x) for x in re.findall(r'<mass value="([^"]+)"', xml)]
    print(f"gender_factor={gf}: success={res.success} sum(mass)={sum(masses):.4f} (requested 80.0)")
model = pin.buildModelFromXML(xml, pin.JointModelFreeFlyer()); data = model.createData(); q = pin.neutral(model)
# ... forward kinematics at neutral, at knee = -90 deg and at elbow = +90 deg, print frame origins
```

Actual output:

```text
gender_factor=0.0: success=True sum(mass)=85.2970 (requested 80.0)  thigh mass=[11.36]
gender_factor=1.0: success=True sum(mass)=85.2970 (requested 80.0)  thigh mass=[11.36]
pelvis_to_lumbar_dof1 <axis xyz="1 0 0"/> <limit lower="-3.1415926535897931" upper="3.1415926535897931" effort="1000" velocity="10"/>
pelvis_to_left_thigh_dof1 axis 0 0 1, limits ±π ; pelvis_to_left_thigh_dof3 axis 1 0 0, limits ±π
left_thigh_to_left_shin axis 1 0 0 limit -2.618..0 ; left_upper_arm_to_left_forearm axis 1 0 0 limit 0..2.618
<link name="left_thigh"> inertial origin xyz="0 0 0", mass 11.36, ixx=iyy=0.16663, izz=0.012943; visual origin 0 0 0 cylinder r=0.04851 length=0.34398
neutral: hip [0, 0.18, -0.07] knee [0, 0.18, -0.511] ankle [0, 0.18, -0.954] L shoulder [0, 0.207, 0.54]
knee=-90deg: ankle at [0, -0.263, -0.511] (knee at [0, 0.18, -0.511])
elbow=+90deg: wrist at [0, 0.49, 0.185] (elbow at [0, 0.227, 0.185])
whole-body COM (pelvis frame): [0, 0, 0.0697]
```

The existing test cannot catch any of this (`test_integration_roundtrip.py:356-359`):

```python
        # Allow generous tolerance since parametric builder distributes mass
        # across many segments with approximation
        assert total_mass > target_mass * 0.5, (
            f"Total mass {total_mass} is less than 50% of target {target_mass}"
```

## Why It Is Wrong

- Mass: segment mass fractions of a whole body must sum to 1 (de Leva 1996, Table 4 sums to 100 %). The fallback
  table double-counts (head 0.069 already contains the neck in de Leva's head+neck row, and a separate neck 0.024
  is added; the three trunk parts sum to 0.467 against de Leva's whole-trunk 0.4346).
- COM: the left/right axis of this model is Y (hips at y = ±0.18), the long axis is Z. The thigh COM must lie
  between hip (z = −0.07) and knee (z = −0.511), about 41 % of the way down (de Leva thigh CM 40.95 %). It is at
  the hip, and the 0.344 m cylinder straddles the hip joint. Whole-body COM lands 0.07 m above the pelvis origin;
  for a standing human it lies near the pelvis/lumbar boundary only when the legs carry their mass below the hips.
- Hinge axes: with left/right = Y, the mediolateral flexion axis is Y. A rotation about X moves the distal
  segment in the Y–Z (frontal) plane, which the output shows: at knee = −90° the ankle is at y = −0.263, i.e. it has
  crossed the midline.
- Limits: the builder declares e.g. `limits=(-math.radians(30), math.radians(30))` for the lumbar joint (`:405`) but
  the `REVOLUTE`-only guard discards them and `URDFWriter` then falls back to `JointLimits()` (±π, 1000, 10).

## Impact

Anyone calling `quick_urdf(height_m, mass_kg)` or the generation REST/CLI route gets a model whose whole-body mass,
segment gravity torques (thigh gravity moment about the hip is exactly zero at all postures), inertia about every
joint, and knee/elbow kinematics are wrong, with `success=True` and no warning. The primary golfer model
(`spec_export` → `motion_matching`) does not use this builder, which is why this is High and not Critical.

## Fix Specification

1. In `ParametricBuilder.add_segment` compute the segment COM offset along the segment's long axis and store it in
   `Inertia.center_of_mass`; set `visual_origin`/`collision_origin` to the segment mid-point. For limb segments
   that hang down from the proximal joint the long axis is −Z: `com = (0, 0, −c·L)` and `mid = (0, 0, −L/2)`, with
   `c` the de Leva CM fraction from the proximal end. For trunk segments stacked upward use +Z. Add an explicit
   `direction` field to the segment spec (`"down"`/`"up"`) rather than inferring it.
2. Replace the fallback ratio literals with `humanoid_character_builder.core.anthropometry.get_segment_mass_ratio`
   (see UD-L-13 for the broken import) and, after all segments are added, renormalise so that
   `sum(link.inertia.mass) == mass_kg` to 1e-9 relative; raise `ValueError` if the pre-normalisation sum is outside
   [0.98, 1.02].
3. Change the knee and elbow `SegmentJoint` axes (`:548`, `:629`) to the mediolateral axis of this model, `(0, 1, 0)`,
   and choose the limit signs so that positive elbow flexion and negative knee flexion move the distal segment
   forward/backward in the X–Z plane (verify with the forward-kinematics test below, do not guess the sign).
4. In `_create_segment_joint` pass limits for `UNIVERSAL` and `GIMBAL` joints too, as a list with one
   `JointLimits` per DOF; extend `SegmentJoint.limits` to accept a per-DOF sequence. Remove the silent `JointLimits()`
   fallback in the gimbal/universal expansion (`builders/urdf_writer.py` `_expand_gimbal_joint` and its duplicate
   in `core/composite_joints.py`): raise when a multi-DOF joint has no limits.
5. Do NOT relax `test_parametric_mass_distribution`; replace its assertion (see Tests). Do NOT keep the 1.056 table
   as an "approximation".
6. Record the change in the calculation reference required by `AGENTS.md` ("Calculation References and Design
   Manual") and mirror to Tools per the seam ruling.

## Tests to Add

`tests/unit/tools/model_generation/test_parametric_humanoid_physics.py`:

- `test_total_mass_matches_request`: for (1.60, 55), (1.80, 80), (1.95, 110) assert
  `abs(sum(masses) − mass_kg) ≤ 1e-6·mass_kg`.
- `test_limb_com_between_joints`: load the URDF in Pinocchio (skip if missing); for thigh, shin, upper arm, forearm
  assert the link COM world z lies strictly between proximal and distal joint z and at `c ± 0.02` of the length
  (c from de Leva Table 4).
- `test_knee_and_elbow_flex_in_sagittal_plane`: at knee = −90° and elbow = +90° assert the distal joint's lateral
  coordinate changes by < 1 mm and its fore-aft coordinate changes by segment length ± 1 mm.
- `test_multi_dof_limits_preserved`: lumbar DOF limits equal ±30° (0.5236 rad ± 1e-9), no joint has ±π limits
  unless declared.
- `test_gender_factor_changes_mass_distribution`: thigh mass differs between `gender_factor` 0 and 1.

## Acceptance Criteria

- [ ] Sum of link masses equals the requested mass within 1e-6 relative for three body sizes.
- [ ] Every limb link COM lies between its proximal and distal joints at the de Leva fraction ± 0.02.
- [ ] Knee and elbow motion stays in the sagittal plane (lateral excursion < 1 mm).
- [ ] No expanded DOF carries a default ±π / 1000 N·m limit that was not declared.
- [ ] `test_parametric_mass_distribution` no longer uses a 50 % tolerance.

## Size and Dependencies

M–L (≈400–500 lines with tests). Depends on UD-L-13 (anthropometry import) and should land after UD-L-04 so the
capsule inertias are right. Split: PR 1 mass normalisation + COM/visual origins; PR 2 joint axes and limits.

## Reproduction Scripts

- [`param_builder.py.txt`](../evidence/UD-L/param_builder.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
