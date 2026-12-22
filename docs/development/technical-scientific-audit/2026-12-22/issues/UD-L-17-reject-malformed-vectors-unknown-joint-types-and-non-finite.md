# UD-L-17: Reject Malformed Vectors, Unknown Joint Types and Non-Finite Values in the Rust URDF Parser

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-17`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | implementation-bug                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-05`                                                                                                 |
| Shares Files With        | None                                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | issue #7659 referenced in code (strict validation) — partly implemented                                   |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `rust_core/upstream-urdf/src/ast.rs` (lines 51-53)
- `rust_core/upstream-urdf/src/parser/urdf.rs` (lines 184-185, 257-263)

## Problem

The crate documents that it "must reject malformed numeric attributes … instead of silently substituting
defaults". That holds for scalar attributes (`attr_f64`) but not for vector attributes or the joint type, which use
`.ok()` + `unwrap_or(default)`. The domain validation also accepts infinite mass and tensors that violate the
triangle inequality.

## Evidence

`parser/urdf.rs:257-263`:

```rust
            let xyz = attrs
                .get("xyz")
                .and_then(|s| parse_vec3(s).ok())
                .unwrap_or([0.0; 3]);
            let rpy = attrs
                .get("rpy")
                .and_then(|s| parse_vec3(s).ok())
                .unwrap_or([0.0; 3]);
```

`parser/urdf.rs:184-185`: `.and_then(|s| JointKind::from_str(s).ok()).unwrap_or(JointKind::Fixed);`
`ast.rs:51-53`: `fn is_strictly_positive(x: f64) -> bool { x > 0.0 }` (documented as "finite-ish"; `inf > 0.0`).

Reproduction: the crate was copied to the work directory, built with `cargo test`, with one added test that feeds
single-attribute corruptions of a valid document to `parse_urdf_str` (the strict entry point).

```rust
let cases = [
  ("joint origin xyz typo", r#"<origin xyz="0 0 -0.4" rpy="0 0 0"/><axis"#, r#"<origin xyz="0 0 -0,4" rpy="0 0 0"/><axis"#),
  ("inertial origin 2 values", r#"<origin xyz="0 0 0.5" rpy="0 0 0"/><mass"#, r#"<origin xyz="0 0.5" rpy="0 0 0"/><mass"#),
  ("joint type typo", r#"type="revolute""#, r#"type="revolut""#),
  ("mesh scale 1 value", r#"scale="0.001 0.001 0.001""#, r#"scale="0.001""#),
  ("axis typo", r#"<axis xyz="1 0 0"/>"#, r#"<axis xyz="1 0 O"/>"#),
  ("inertia triangle violation", r#"izz="0.05""#, r#"izz="5.0""#),
  ("mass inf", r#"<mass value="1.0"/>"#, r#"<mass value="inf"/>"#),
];
```

Actual output (abridged to the changed field):

```text
ACCEPTED  joint origin xyz typo:      joint origin xyz [0.0, 0.0, 0.0]            (was [0, 0, -0.4])
ACCEPTED  inertial origin 2 values:   inertial origin xyz [0.0, 0.0, 0.0]         (was [0, 0, 0.5])
ACCEPTED  joint type typo:            kind: Fixed                                 (was Revolute)
ACCEPTED  mesh scale 1 value:         scale [1.0, 1.0, 1.0]                       (was 0.001 ×3)
ACCEPTED  axis typo:                  axis [0.0, 0.0, 1.0]                        (was [1, 0, 0])
ACCEPTED  inertia triangle violation: ixx 0.1, iyy 0.1, izz 5.0
ACCEPTED  mass inf:                   mass: inf
```

## Why It Is Wrong

Each accepted case changes kinematics or mass properties silently: a joint collapses onto its parent, a COM moves
0.5 m, a revolute joint becomes rigid, a millimetre mesh becomes 1000× larger, the hinge axis changes. A physical
inertia tensor's principal moments satisfy `I_a + I_b ≥ I_c`; (0.1, 0.1, 5.0) is not realisable. The Python parser
raises `ValueError` on the same vector typos (`float("-0,4")`), so the two backends disagree on identical input.

## Impact

Opt-in path (`UPSTREAM_URDF_USE_RUST=1`, `urdf_parser.py:263-293`) and any direct crate user. Because the Python
caller falls back to the pure-Python parser only when the Rust parser _fails_, these silent acceptances bypass the
fallback.

## Fix Specification

1. Replace every `.and_then(|s| parse_vecN(s).ok()).unwrap_or(default)` by: attribute absent → default; attribute
   present → `parse_vecN(s)?` (propagate `UrdfError::Parse` with element and attribute name). Applies to origin
   `xyz`/`rpy`, axis `xyz`, box `size`, mesh `scale`, material `rgba`.
2. Unknown joint `type` → `UrdfError::Schema("joint {name}: unknown type {s}")`; missing `type` → error (URDF
   requires it).
3. `is_strictly_positive`: `x.is_finite() && x > 0.0`; additionally require all six inertia components finite.
4. Add the triangle-inequality check on principal moments (eigenvalues of the symmetric 3×3; a closed-form
   symmetric eigen-solver or the `I_xx + I_yy ≥ I_zz` family applied to eigenvalues) with relative tolerance 1e-9,
   in `Inertial::validate`.
5. Default joint axis `(1, 0, 0)` (UD-L-05 step 3).
6. Do NOT move these checks to the lenient parser's exclusion list; malformed numbers are structural errors.

## Tests to Add

`rust_core/upstream-urdf/tests/validate.rs`: one test per case above expecting `Err(UrdfError::Parse(_))` or
`Schema(_)`; `non_finite_mass_rejected`; `triangle_inequality_rejected`; `default_axis_is_x`. Python:
`tests/unit/tools/model_generation/test_urdf_backend_parity.py` asserting both backends raise on the same inputs
(skip when the wheel is absent).

## Acceptance Criteria

- [ ] All seven corrupted documents are rejected by `parse_urdf_str`.
- [ ] `cargo test -p upstream-urdf` passes with the new tests.
- [ ] Rust and Python parsers agree (accept/reject and values) on the shared fixture set.

## Size and Dependencies

S–M (≈150 lines Rust + tests). Coordinate default-axis change with UD-L-05.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
