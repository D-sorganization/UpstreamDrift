# UD-L-06: Fix `MJCFConverter` Euler Convention, Inertia-Frame Handling, Fabricated Inertials and Injected Damping

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-06`                                                                                                 |
| Severity                 | High                                                                                                      |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | L                                                                                                         |
| Suggested Assignee       | Senior agent or interactive session                                                                       |
| Wave                     | 1                                                                                                         |
| Depends On               | `UD-L-05`                                                                                                 |
| Related                  | None                                                                                                      |
| Shares Files With        | `UD-L-05`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none (related residual #8888)                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compared the converter with MuJoCo. For `euler="20 -35 60"` the converted body is misoriented by 40.9°, because MuJoCo's default sequence is intrinsic. A body whose mass comes from its geoms went from 5.6 to 1.0 kg, and `inertial quat` was ignored. In the other direction, damping 0.5 is injected, inertial `rpy` is dropped and an inertia-free base link gets an invented 1 kg. Bundled models show it too: `humanoid.xml` weighs 37.4 kg in MuJoCo and 13.0 kg after conversion; the Allegro left hand goes from 0.65 to 21.0 kg. This is user-facing: the Model Explorer tile runs MJCF files through the same converter (`model_as_urdf`). The invented link mass on URDF input overlaps UD-L-05 item 2.

## Locations

- `src/shared/python/model_generation/converters/mjcf_converter.py` (lines 204-209, 584-587, 85)

## Problem

MJCF → URDF:

1. MJCF `euler` angles are decoded with scipy's lowercase `"xyz"` (extrinsic); MuJoCo's default `eulerseq="xyz"`
   is intrinsic (rotating-frame). Any body or geom with a multi-axis `euler` gets the wrong orientation.
   `compiler/eulerseq` is never read, and `axisangle`, `xyaxes` and `zaxis` are not decoded at all (by reading).
2. A body without an explicit `<inertial>` — the normal MuJoCo case, where mass comes from geoms — becomes a
   1 kg, 0.1 kg·m² link.
3. `<inertial quat="…">` (the principal-axis orientation MuJoCo itself writes when saving a model) is ignored.

URDF → MJCF:

4. `<inertial><origin rpy>` is dropped (see UD-L-05), so `fullinertia` is written in the wrong frame.
5. Every joint receives `damping="0.5"` (class default plus per-joint attribute) even when the URDF has no
   `<dynamics>` element.
6. Numbers are written with `.6g`, which measurably perturbs the dynamics.

## Evidence

`mjcf_converter.py:204-209`:

```python
    else:
        euler_str = elem.get("euler")
        if euler_str:
            angles = [float(value) for value in euler_str.split()]
            angles = _mjcf_angles_to_radians(angles, angle_unit)
            rpy = tuple(Rotation.from_euler("xyz", angles).as_euler("xyz"))
```

`mjcf_converter.py:584-587` and `:617`:

```python
        inertia = Inertia(ixx=0.1, iyy=0.1, izz=0.1, mass=1.0)
        inertial_elem = body_elem.find("inertial")
        if inertial_elem is None:
            return inertia
        ...
        return Inertia(ixx=0.1, iyy=0.1, izz=0.1, mass=mass, center_of_mass=com)
```

Reproduction A (`../evidence/UD-L/mjcf_conv.py.txt`), MJCF → URDF against MuJoCo itself:

```python
MJCF = """<mujoco model="arm"><compiler angle="degree"/><worldbody>
  <body name="upper" pos="0 0 1" euler="30 40 50">
    <joint name="shoulder" type="hinge" axis="0 1 0" range="-90 90"/>
    <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.04" density="1000"/>
    <body name="lower" pos="0 0 -0.3"><joint name="elbow" type="hinge" axis="0 1 0" range="0 140"/>
      <inertial pos="0 0 -0.12" mass="1.2" diaginertia="0.008 0.008 0.0006" quat="0.7071068 0.7071068 0 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03"/></body></body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(MJCF); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
urdf = MJCFConverter().mjcf_to_urdf(MJCF)
```

Actual output:

```text
MuJoCo  : masses [1.776 1.2  ]  upper xquat(wxyz) [0.7852 0.36   0.1966 0.4638]
scipy from_euler('xyz') quat(wxyz): [0.86   0.0808 0.4022 0.3034]
scipy from_euler('XYZ') quat(wxyz): [0.7852 0.36   0.1966 0.4638]
upper <inertial> <origin xyz="0 0 0" rpy="0 0 0"/> <mass value="1"/> <inertia ixx="0.10000000000000001" ... izz="0.10000000000000001"/>
lower <inertial> <origin xyz="0 0 -0.12" rpy="0 0 0"/> <mass value="1.2"/> <inertia ixx="0.008..." iyy="0.008..." izz="0.0006"/>
<joint name="shoulder" type="revolute"> ... <origin xyz="0 0 1" rpy="0.5235987755982987 0.6981317007977319 0.87266462599716466"/>
MuJoCo lower I_com (body axes) diag: [0.008  0.0006 0.008 ]
```

The converted `upper` link weighs 1 kg (MuJoCo: 1.776 kg from the geom); the shoulder origin carries the raw Euler
triple as URDF fixed-axis rpy, which is the `[0.86, 0.0808, 0.4022, 0.3034]` rotation, not MuJoCo's; the `lower`
link's principal axes are swapped (slender axis is body-y in MuJoCo, body-z in the URDF).

Reproduction B (`../evidence/UD-L/urdf2mjcf.py.txt`), URDF → MJCF: a 2-DOF arm whose upper link has
`<inertial><origin xyz="0.02 0 -0.15" rpy="0.3 0.2 0.1"/>` and no `<dynamics>` on either joint.

```text
<inertial mass="2" pos="0.02 0 -0.15" fullinertia="0.02 0.021 0.004 0.001 0.002 -0.0015"/>      (no quat)
<joint name="shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5"/>
MuJoCo M(q):   [[0.219669 0.] [0. 0.02528]]     Pinocchio M(q) on the source URDF: [[0.219241 0.] [0. 0.02528]]
gravity torque mj: [2.08567 1.32489]  pin: [2.08638 1.32534]
joint damping in MJCF: [0.5 0.5]
```

## Why It Is Wrong

- MuJoCo XML reference, `compiler/eulerseq`: default `"xyz"`; lower-case letters denote rotations about axes that
  rotate with the frame (intrinsic), upper-case about fixed axes. scipy uses the opposite letter-case convention
  (lower-case = extrinsic). MuJoCo's own `xquat` equals scipy `'XYZ'`, as printed.
- When `<inertial>` is absent MuJoCo derives mass, COM and inertia from the body's geoms
  (`compiler/inertiafromgeom="auto"`); 1 kg / 0.1 kg·m² is unrelated to the model.
- MJCF `inertial/quat` is the orientation of the inertial (principal) frame in the body frame; URDF expects the
  tensor in the frame given by `<inertial><origin rpy>`. Either carry the rotation or rotate the tensor.
- URDF `<dynamics damping>` defaults to 0.

## Impact

Converted models have wrong link orientations (kinematics), wrong masses and inertias, and extra joint damping.
Because MuJoCo-saved XML always uses `inertial quat` for bodies with products of inertia, and hand-written MJCF
usually has no `<inertial>` at all, the MJCF → URDF direction is wrong for essentially every real MuJoCo model.
The cross-engine comparison promise of the platform is undermined when one engine's model is produced this way.

## Fix Specification

1. Euler: read `compiler/eulerseq` (default `"xyz"`); convert with scipy using the swapped letter case
   (`seq.upper()` for MuJoCo lower-case intrinsic letters, `seq.lower()` for MuJoCo upper-case). Then produce URDF
   rpy with `.as_euler("xyz")` (extrinsic), as today. Add decoding of `axisangle`, `xyaxes`, `zaxis`; raise
   `ValueError` for any orientation attribute that is not handled — never fall through to identity.
2. Bodies without `<inertial>`: do not invent values. Preferred: when `mujoco` is importable, compile the source
   with `mujoco.MjModel.from_xml_string` and read `body_mass`, `body_ipos`, `body_iquat`, `body_inertia` for every
   body (this also resolves `fromto`, defaults classes, `density`, mesh inertia and `eulerseq` exactly). Fallback
   without `mujoco`: compute from primitive geoms with `density` (default 1000 kg/m³) using the primitives module;
   if that is impossible (meshes), raise an error naming the body.
3. `inertial quat`: rotate the principal tensor into the body frame, `I_body = R diag(d) Rᵀ`, and write full
   URDF inertia with `rpy="0 0 0"`; same for `fullinertia` (already body-frame).
4. URDF → MJCF: after UD-L-05 the `Inertia` components are in the link frame, so `fullinertia` is correct; add a
   regression test. Emit joint damping only when the URDF declares it; remove `<joint damping=…>` from the generated
   `<default>` unless the user configured `MJCFConfig.default_damping` explicitly (make its default `0.0`). Also emit
   `frictionloss` from URDF `friction`, and actuator `ctrlrange`/`forcerange` from `effort` (or omit actuators —
   decide and document; today every joint gets a gear-1 motor with no range).
5. Write floats with `repr`-quality precision (`:.17g`, as `URDFWriter` does), not `.6g`.
6. Do NOT special-case the test fixtures; do NOT silently ignore unknown MJCF attributes that change physics
   (`childclass`, `<default>` classes, `mesh scale`): either support them through the compiled-model route or raise.

## Tests to Add

`tests/unit/tools/model_generation/test_mjcf_converter_physics.py` (all `pytest.importorskip("mujoco")`, and
`pinocchio` where used):

- `test_euler_matches_mujoco`: for `euler="30 40 50"` (degree) and `eulerseq` in {default, "XYZ", "zyx"}, the URDF
  joint origin rotation matrix equals MuJoCo's `xmat` within 1e-9.
- `test_geom_derived_mass`: converted link mass equals `m.body_mass` within 1e-9 relative for a body with one
  capsule geom and no `<inertial>`.
- `test_inertial_quat_rotated`: Pinocchio spatial inertia of the converted link equals MuJoCo's
  (`R diag(body_inertia) Rᵀ` at `body_ipos`) within 1e-9.
- `test_urdf_to_mjcf_mass_matrix`: for the 2-DOF arm, `M(q)` from MuJoCo equals Pinocchio's CRBA on the source URDF
  within 1e-9 at three random `q`; gravity torques within 1e-9; `dof_damping` all zero.
- `test_unhandled_orientation_raises`.

## Acceptance Criteria

- [ ] MJCF → URDF reproduces MuJoCo body orientation, mass, COM and inertia to 1e-9 for the reproduction model.
- [ ] URDF → MJCF reproduces the Pinocchio mass matrix and gravity vector to 1e-9 and adds no damping.
- [ ] No link produced by conversion has mass 1.0 / inertia 0.1 unless the source says so.

## Size and Dependencies

L (≈500–700 lines). Split: PR 1 orientation handling + tests; PR 2 inertial handling (compiled-model route);
PR 3 URDF → MJCF damping/precision/actuators. Depends on UD-L-05.

## Reproduction Scripts

- [`mjcf_conv.py.txt`](../evidence/UD-L/mjcf_conv.py.txt)
- [`urdf2mjcf.py.txt`](../evidence/UD-L/urdf2mjcf.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
