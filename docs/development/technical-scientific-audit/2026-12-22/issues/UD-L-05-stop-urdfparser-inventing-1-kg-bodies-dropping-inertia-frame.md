# UD-L-05: Stop `URDFParser` Inventing 1 kg Bodies, Dropping Inertia-Frame Rotations and Using the Wrong Default Axis

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-05`                                                                                                 |
| Severity                 | High                                                                                                      |
| Category                 | implementation-bug                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 1                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-06`                                                                                                 |
| Shares Files With        | `UD-L-06`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Parsed and rewrote a small robot whose moving joint omits `<axis>` and which has two frame-only links. The joint changed from x to z, moving mass rose from 1.5 to 2.5 kg, damping went from 0 to 0.5, and the inertial `rpy` was zeroed, all without a warning. Pinocchio and MuJoCo both read a missing axis as x, matching the URDF rule. The repository's own files are affected: `driver.urdf` goes from 0.31 to 1.31 kg, `two_link_arm.urdf` from 2 to 4 kg, `golfer.urdf` from 77.97 to 78.97 kg. **Reach:** the CLI, the model library and the editor use this parser. The Model Explorer tile passes URDF text through unparsed, and no `src` URDF I scanned omits an axis on a moving joint, so the fabricated mass is the part that bites today. The Rust-backed facade has the same defaults.

## Locations

- `rust_core/upstream-urdf/src/ast.rs` (lines 299-301)
- `src/shared/python/model_generation/converters/_urdf_rust_facade.py` (lines 303)
- `src/shared/python/model_generation/converters/mjcf_converter.py` (lines 155-156)
- `src/shared/python/model_generation/converters/urdf_parser.py` (lines 377-384)

## Problem

The pure-Python URDF parser (the default path; the Rust parser is opt-in) changes the physics of the model it reads:

1. A link with no `<inertial>` element (a massless frame link — `base_link`, tool frames, sensor frames) is given
   `mass = 1.0 kg` and `I = diag(0.1, 0.1, 0.1) kg·m²`.
2. `<inertial><origin rpy="…">` is ignored; the inertia components are kept but the frame they are expressed in is
   silently reset to the link frame.
3. A joint with no `<axis>` element gets `(0, 0, 1)`; the URDF specification default is `(1, 0, 0)`.
4. Missing `<limit>`/`<dynamics>` attributes are replaced by ±π, 1000 N·m, 10 rad/s and damping 0.5 instead of the
   specification defaults (0).

## Evidence

`urdf_parser.py:381-384`:

```python
        inertial_elem = elem.find("inertial")
        if inertial_elem is not None:
            return self._parse_inertial(inertial_elem)
        return Inertia(ixx=0.1, iyy=0.1, izz=0.1, mass=1.0)
```

`urdf_parser.py:510-514`:

```python
        axis_elem = elem.find("axis")
        if axis_elem is not None:
            xyz_str = axis_elem.get("xyz", "0 0 1")
            return tuple(float(v) for v in xyz_str.split())
        return (0.0, 0.0, 1.0)
```

`urdf_parser.py:547-553` reads only `xyz` from the inertial origin (no `rpy`), and `:537` is
`damping=float(dynamics_elem.get("damping", 0.5))`.

Reproduction 1 (`../evidence/UD-L/urdf_roundtrip.py.txt`): parse → write, then compare with Pinocchio (urdfdom) on the original text.

```python
SRC = """<robot name="rt">
  <link name="base_link"/>
  <link name="body"><inertial><origin xyz="0 0 0.2" rpy="0 1.5707963267948966 0"/><mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.30"/></inertial></link>
  <link name="tool_frame"/>
  <joint name="base_to_body" type="fixed"><parent link="base_link"/><child link="body"/></joint>
  <joint name="wrist" type="revolute"><parent link="body"/><child link="tool_frame"/>
    <origin xyz="0 0 0.4"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="5" velocity="2"/></joint>
</robot>"""
m = URDFParser().parse(SRC); out = URDFWriter().write(m.name, m.links, m.joints, m.materials)
# build both with pin.buildModelFromXML(xml, pin.JointModelFreeFlyer()) and print total mass and root-body inertia
```

Actual output:

```text
original : total mass 2.000 kg | root body mass 2.000 kg, COM [0. 0. 0.2],    diag(I_com) [0.3  0.05 0.02]
roundtrip: total mass 4.000 kg | root body mass 3.000 kg, COM [0. 0. 0.1333], diag(I_com) [0.1467 0.1767 0.4]
[('base_link', '1', '<inertia ixx="0.10000000000000001" ...'), ('body', '2', ...), ('tool_frame', '1', '<inertia ixx="0.10000000000000001" ...')]
<link name="body"> <inertial> <origin xyz="0 0 0.20000000000000001" rpy="0 0 0"/> <mass value="2"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.050000000000000003" iyz="0" izz="0.29999999999999999"/>
```

Reproduction 2 (`../evidence/UD-L/axis_default.py.txt`): a revolute joint with no `<axis>`.

```text
repo parser axis for a joint with no <axis>: (0.0, 0.0, 1.0)      written back as <axis xyz="0 0 1"/>
original via urdfdom/pinocchio joint type: JointModelRX | gravity torque at q=0.5: [0.9406]
after repo parse+write      joint type: JointModelRZ | gravity torque at q=0.5: [0.]
```

## Why It Is Wrong

- URDF: a link without `<inertial>` has zero mass and zero inertia (urdfdom and Pinocchio treat it as a
  massless frame, as the reproduction shows). Adding 1 kg per frame link doubles the mass of the test robot.
- URDF `<inertial><origin rpy>` is the orientation of the frame in which `ixx…izz` are given. Dropping it while
  keeping the components is a similarity transform that was not applied: here the true body-frame tensor is
  `diag(0.30, 0.05, 0.02)` and the parser stores `diag(0.02, 0.05, 0.30)`.
- URDF joint `<axis>`: "defaults to (1,0,0)" (ROS URDF XML specification, `joint` element); urdfdom/Pinocchio
  confirm (`JointModelRX`).
- URDF `<dynamics damping>` defaults to 0; a 0.5 N·m·s/rad damper on every joint is a large fabricated torque for
  small joints.

## Impact

Every model that passes through the library/editor/REST/CLI load → save or load → convert path can gain mass
(1 kg per frame link), lose inertia-frame orientation, change joint axes and gain damping, with no warning. The
written URDF is then consumed by Pinocchio/MuJoCo/Drake as if it were the user's model.

## Fix Specification

1. `Link.inertia` must be able to say "no inertial": make it `Inertia | None` (preferred) or add
   `Inertia.massless()` returning mass 0 and zero tensor with an `is_massless` flag. `_parse_link_inertial` returns
   that when `<inertial>` is absent; `URDFWriter` omits the `<inertial>` element for such links; the MJCF writer
   already skips links with `mass <= 0` (`mjcf_converter.py:155-156`).
2. In `_parse_inertial`: require `<mass value>` and all six `<inertia>` attributes when `<inertial>` is present;
   raise `ValueError` naming the link when one is missing instead of substituting 1.0 / 0.1. Parse `rpy`; store
   it on `Inertia` (new field `frame_rpy`) **or** rotate the tensor into the link frame immediately:
   `I_link = R I Rᵀ` with `R = Rotation.from_euler("xyz", rpy).as_matrix()` (URDF rpy is fixed-axis x-y-z). Pick
   the rotation approach — it keeps one invariant ("`Inertia` components are in the link frame at the COM").
3. Default axis `(1.0, 0.0, 0.0)` in `urdf_parser.py:514`, in `core/types.py:653` (`Joint.axis` default), in
   `_urdf_rust_facade.py:303` and in `rust_core/upstream-urdf/src/ast.rs:299-301`. Grep for callers that construct
   `Joint(...)` without an axis and relied on z; make them pass the axis explicitly.
4. Limits/dynamics: when an attribute is absent use the URDF default (0), not ±π/1000/10/0.5; for `revolute` and
   `prismatic` joints with no `<limit>` raise (the specification requires it). Change `JointDynamics.damping`
   default (`core/types.py:549,558`) to 0.0.
5. Apply the same rules in `_urdf_rust_facade.parsed_model_from_rust_ast` so both backends agree.
6. Do NOT keep the 1 kg default "for simulator stability"; if a caller needs a regularised model it must ask for it
   explicitly (e.g. `URDFWriter(regularize_massless=…)`), and the result must be labelled.

## Tests to Add

`tests/unit/tools/model_generation/test_urdf_parser_fidelity.py`:

- `test_massless_link_stays_massless`: the document above; total mass after parse → write equals 2.0 ± 1e-12 when
  loaded by Pinocchio (skip if unavailable) and, without Pinocchio, by summing `<mass>` elements.
- `test_inertial_rpy_respected`: Pinocchio spatial inertia of `body` equal (1e-12) before and after the round trip.
- `test_default_axis_is_x`: joint with no `<axis>` → `(1, 0, 0)`.
- `test_missing_inertia_attribute_raises`, `test_missing_limit_on_revolute_raises`,
  `test_default_damping_is_zero`.
- `test_rust_and_python_backends_agree` (skip when the wheel is absent).

## Acceptance Criteria

- [ ] Round trip of the reproduction document preserves total mass (2.000 kg) and the body's inertia tensor.
- [ ] A joint without `<axis>` is parsed as `(1, 0, 0)` by both backends.
- [ ] No numeric default other than the URDF-specified ones is substituted silently.

## Size and Dependencies

M (≈300 lines; touches `core/types.py` type of `Link.inertia`, so expect follow-on edits in editor/library code).
Land before UD-L-06, which shares the `Inertia` frame convention.

## Reproduction Scripts

- [`axis_default.py.txt`](../evidence/UD-L/axis_default.py.txt)
- [`urdf_roundtrip.py.txt`](../evidence/UD-L/urdf_roundtrip.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
