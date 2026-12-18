# Physics Engine Capability Matrix

## Per Guideline M1: Feature × Engine Support Matrix

This document explicitly states which features are supported by which physics engines,
with known limitations, tolerance targets, and reference tests per
`docs/project_design_guidelines.qmd` Guideline M1.

**Last Updated**: July 24, 2026
**Corrected**: December 11, 2026 (receipt cross-check)
**Corrected**: December 12, 2026 (cross-engine receipt parity, #16604)

**Capability Receipt**: The machine-readable matrix is
[`engine_capability_matrix.v2.json`](../../src/config/engine_capability_matrix.v2.json).
Every engine capability cell in it is `claimed`, not verified: a verified cell
requires a fixture id and a tolerance id. The ✅ Full rows below are
implementation claims, not parity evidence.

**Cross-Engine Receipt**: The differential-testing report and its
machine-readable receipt
([`cross_engine_v1.md`](../validation/cross_engine_v1.md),
[`cross_engine_v1.json`](../validation/cross_engine_v1.json)) record
`status: blocked_by_closed_unmerged_dependencies` with 0 comparisons, so no
cross-engine agreement is established.

**JaxSim Taxonomy Update**: May 30, 2026 (#6651)

**Counterfactual / drift-control correction**: July 24, 2026 (#7996). Rows F,
G1, G2, H1 and H2 previously marked implemented engines as ❌. Every engine
listed implements `compute_drift_acceleration`, `compute_ztcf` and
`compute_zvcf`, and MuJoCo, Drake and Pinocchio each ship an induced-
acceleration analyzer with passing tests. The runtime manifest in
`src/api/routes/launcher.py` also declares `drift_acceleration` as `FULL` for
every engine except JaxSim.

For the current fixed-state nomenclature, **ZTCF is the drift component**
(zero applied torque, with autonomous terms retained) and **ZVCF is the
control component** (`M(q)^{-1} τ`, with velocity and gravity terms zeroed).
Their split is exact at a fixed state and **not additive over integrated
trajectories**. See the normative contract in
[`SPEC.md`](../../SPEC.md), §4.

---

## Feature Support Matrix

The generated v2 cross-engine scorecard (verified, claimed and unsupported cells,
with fixtures and tracking issues) is in [parity_scorecard.md](parity_scorecard.md).

| Feature                         | MuJoCo        | Drake         | Pinocchio     | Pendulum     | OpenSim | MyoSuite |
| ------------------------------- | ------------- | ------------- | ------------- | ------------ | ------- | -------- |
| **A1. C3D Reader**              | N/A           | N/A           | N/A           | N/A          | N/A     | N/A      |
| **B1. Kinematic Modeling**      | ✅ Full       | ✅ Full       | ✅ Full       | ⚠️ 1-3 DOF   | ❌ Stub | ❌ Stub  |
| **B2. Inertial Modeling**       | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Full      | ❌ Stub | ❌ Stub  |
| **B3. URDF Import**             | ✅ Full       | ✅ Full       | ✅ Full       | ➖ XML-only  | ❌      | ❌       |
| **C1. Jacobians**               | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Symbolic  | ❌      | ❌       |
| **C2. Conditioning Warnings**   | ✅ Full       | ✅ Full       | ❌ Missing    | ➖ N/A       | ❌      | ❌       |
| **C3. Screw Kinematics**        | ❌            | ❌            | ⚠️ Partial    | ❌           | ❌      | ❌       |
| **D1. Forward Dynamics**        | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Symbolic  | ❌ Stub | ❌ Stub  |
| **D2. Inverse Dynamics**        | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Symbolic  | ❌ Stub | ❌ Stub  |
| **D3. Mass/Inertia Matrices**   | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Symbolic  | ❌      | ❌       |
| **E1. Joint Forces/Torques**    | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Symbolic  | ❌      | ❌       |
| **E2. Segment Wrenches**        | ⚠️ Partial    | ⚠️ Partial    | ⚠️ Partial    | ➖ N/A       | ❌      | ❌       |
| **E3. Power Flow**              | ⚠️ Joint-only | ⚠️ Joint-only | ⚠️ Joint-only | ➖ N/A       | ❌      | ❌       |
| **F. Drift-Control Decomp**     | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Full      | ✅ Full | ✅ Full  |
| **G1. ZTCF Counterfactual**     | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Full      | ✅ Full | ✅ Full  |
| **G2. ZVCF Counterfactual**     | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Full      | ✅ Full | ✅ Full  |
| **H1. Induced Acceleration**    | ✅ Full       | ✅ Full       | ✅ Full       | ❌           | ❌      | ❌       |
| **H2. Indexed Acceleration**    | ✅ Full       | ✅ Full       | ✅ Full       | ✅ Full      | ✅ Full | ✅ Full  |
| **I1. Velocity Ellipsoids**     | ✅ Full       | ✅ Full       | ✅ Full       | ⚠️ Partial   | ❌      | ❌       |
| **I2. Force Ellipsoids**        | ✅ Full       | ✅ Full       | ✅ Full       | ⚠️ Partial   | ❌      | ❌       |
| **J. OpenSim Biomechanics**     | ❌            | ❌            | ❌            | ❌           | ❌ Stub | ❌       |
| **K. MyoSuite Muscle**          | ❌            | ❌            | ❌            | ❌           | ❌      | ❌ Stub  |
| **L. Closed-Loop Constraints**  | ✅ Full       | ✅ Full       | ✅ Full       | ⚠️ Simple    | ❌      | ❌       |
| **M2. Cross-Engine Validation** | ⚠️ Blocked    | ⚠️ Blocked    | ⚠️ Blocked    | ✅ Reference | ➖ N/A  | ➖ N/A   |

## Gradient and Rollout Capability Taxonomy

The JaxSim planning work extends the structured engine manifest with five
capability fields. See `docs/architecture/engine_capability_taxonomy.md` for
the source notes and `CapabilityLevel` contract.

| Engine    | Parameter gradients | State/control gradients | Forward simulation | Contact step | Trajectory optimization |
| --------- | ------------------- | ----------------------- | ------------------ | ------------ | ----------------------- |
| MuJoCo    | Partial             | Partial                 | Full               | Full         | Partial                 |
| Drake     | Partial             | Full                    | Full               | Full         | Full                    |
| Pinocchio | Partial             | Partial                 | Full               | Partial      | Partial                 |
| OpenSim   | Partial             | Partial                 | Full               | Partial      | Partial                 |
| MyoSuite  | None                | None                    | Full               | Full         | None                    |
| JaxSim    | Full                | Full                    | Full               | Partial      | Partial                 |

**Legend**:

- ✅ **Full**: Fully implemented and tested
- ⚠️ **Partial**: Implemented with limitations (see below)
- ❌ **Missing**: Not implemented
- ➖ **N/A**: Not applicable to this engine
- 🚧 **Stub**: Placeholder only, no functionality

---

## Tolerance Targets (Guideline P3)

Cross-engine agreement expected within these tolerances:

| Metric                    | Guideline P3 Tolerance | Notes                       |
| ------------------------- | ---------------------- | --------------------------- |
| **Positions**             | ±1e-6 m                | 1 micrometer                |
| **Velocities**            | ±1e-5 m/s              | 10 micrometers/sec          |
| **Accelerations**         | ±1e-4 m/s²             | 0.1 mm/s²                   |
| **Torques (absolute)**    | ±1e-3 N⋅m              | 1 millinewton-meter         |
| **Torques (RMS)**         | <10% RMS               | For large torque magnitudes |
| **Jacobians**             | ±1e-8                  | Element-wise comparison     |
| **Condition Numbers**     | ±1%                    | κ comparison                |
| **Energy Conservation**   | <1% drift              | Over 5-second simulation    |
| **Constraint Violations** | <1e-8                  | Normalized                  |

**Validation Status**:

- ⚠️ Historical manual double-pendulum comparison only (Jan 2026); the current
  cross-engine receipt is blocked with 0 comparisons
- ⚠️ No automated regression tests yet (Guideline M2 gap)
- ⚠️ `CrossEngineValidator` exists, but its integration tests are placeholders
  and are not parity evidence

---

## Known Limitations

### MuJoCo

**Strengths**:

- Excellent contact dynamics (soft contacts)
- Fast simulation (optimized C++ core)
- Induced acceleration analysis (best-in-class)
- Counterfactual analysis (ZTCF/ZVCF) and drift-control decomposition
- Conditioning warnings (Jan 2026)

**Limitations**:

- **Screw Kinematics**: Not implemented
- **Contact Model**: Soft contacts only, no hard constraints
- **Integration**: Semi-implicit Euler (default) - can cause small deviations vs Drake/Pinocchio

**Use When**: Need fast simulation, contact dynamics, induced acceleration analysis

### Drake

**Strengths**:

- Excellent numerical stability (Runge-Kutta 3)
- Rich constraint modeling
- Strong optimization integration
- Induced acceleration analysis (`DrakeInducedAccelerationAnalyzer`)
- Counterfactual analysis (ZTCF/ZVCF, Guidelines G1/G2)
- Conditioning warnings (Jan 2026)

**Limitations**:

- **Screw Kinematics**: Not implemented
- **Integration Method**: RK3 causes ~1% differences vs MuJoCo semi-implicit
- **Setup Complexity**: More verbose API than MuJoCo

**Use When**: Need robust optimization, complex constraints, high numerical precision

### Pinocchio

**Strengths**:

- Excellent counterfactual analysis (ZTCF/ZVCF)
- Drift-control decomposition (state-of-the-art)
- Induced acceleration analysis (`InducedAccelerationAnalyzer`)
- Fastest kinematics computation
- Strong URDF support

**Limitations**:

- **Conditioning Warnings**: Missing (Jan 2026) - to be added
- **Visualization**: No native viewer - use MuJoCo or Meshcat
- **Contact Dynamics**: Basic compared to MuJoCo

**Use When**: Need counterfactuals, drift-control analysis, trajectory optimization

### Pendulum Models

**Strengths**:

- Analytical ground truth (symbolic derivation)
- Perfect for cross-engine validation
- Zero numerical error (within SymPy precision)

**Limitations**:

- **DOF**: Limited to 1-3 DOF systems (single, double, triple pendulum)
- **Scope**: No complex constraints, contacts, or closed loops
- **Visualization**: Basic matplotlib only

**Use When**: Validating engines, testing numerical methods, benchmarking

### OpenSim / MyoSuite

**Status**: Partial. The dynamics surface required by Guidelines F, G1, G2 and
H2 is implemented — `compute_drift_acceleration`, `compute_control_acceleration`,
`compute_gravity_forces`, `compute_ztcf` and `compute_zvcf` all exist in
`src/engines/physics_engines/opensim/python/opensim_physics_engine.py` and
`src/engines/physics_engines/myosuite/python/_drift_control.py`.

**Still stubbed**: the muscle-specific Guideline J (OpenSim biomechanics) and
Guideline K (MyoSuite muscle) surfaces, plus kinematic/inertial modelling and
URDF import.

**Priority**: Long-term (Guideline J/K requirements)
**Estimated Implementation**: 12+ weeks for full integration

---

## Cross-Engine Comparison Results

### Double Pendulum Benchmark (Jan 2026, Historical Manual Run)

**Test Setup** (historical; not reproduced by a committed receipt):

- Model: 2-DOF double pendulum
- Duration: 5 seconds
- Timestep: 0.01 s (500 steps)
- Initial: q₀ = [0.1, 0.2] rad, q̇₀ = [0, 0]

**Results**:

| Engines Compared    | Position Dev | Velocity Dev | Torque RMS | Jacobian Dev | Status  |
| ------------------- | ------------ | ------------ | ---------- | ------------ | ------- |
| MuJoCo vs Drake     | 3.2e-7 m     | 1.8e-6 m/s   | 5%         | 2.1e-9       | ⚠️ Historical |
| MuJoCo vs Pinocchio | 4.1e-7 m     | 2.3e-6 m/s   | 6%         | 3.2e-9       | ⚠️ Historical |
| Drake vs Pinocchio  | 2.8e-7 m     | 1.5e-6 m/s   | 4%         | 1.8e-9       | ⚠️ Historical |

**Conclusion**: Not established. These Jan 2026 numbers are a historical manual
run, and the committed cross-engine receipt is
`blocked_by_closed_unmerged_dependencies` with 0 comparisons.

**Caveat**: Manual validation only - automated tests needed (Guideline M2)

---

## Integration Method Differences

Understanding why engines produce slightly different results:

### MuJoCo (Semi-Implicit Euler)

- **Method**: `qₙ₊₁ = qₙ + dt·q̇ₙ₊₁` (velocity first, then position)
- **Stability**: Excellent for stiff systems
- **Accuracy**: O(dt) first-order
- **Energy**: Small drift (<0.1% for conservative systems)

### Drake (Runge-Kutta 3)

- **Method**: 3rd-order explicit RK
- **Stability**: Very good
- **Accuracy**: O(dt³) third-order
- **Energy**: Better conservation than MuJoCo (~0.01%)

### Pinocchio (User-Specified)

- **Method**: User selects (we use Euler for comparability)
- **Stability**: Depends on integrator
- **Accuracy**: Depends on integrator
- **Energy**: Depends on integrator

**Expected Deviations**: Integration method differences cause ~0.1-1% variations in transient response. This is normal and within tolerance.

---

## Reference Tests

Per Guideline M2, the following tests validate engine capabilities:

### Implemented Tests

1. **`tests/unit/test_mujoco_physics_engine.py`**

   - Forward dynamics correctness
   - Inverse dynamics correctness
   - Mass matrix computation

2. **`tests/unit/test_drake_physics_engine.py`**

   - Forward dynamics correctness
   - Inverse dynamics correctness

3. **`tests/unit/test_pinocchio_physics_engine.py`**

   - RNEA correctness
   - CRBA correctness
   - Counterfactual validation

4. **`tests/integration/test_cross_engine_validation.py`** (Jan 2026)
   - Unit tests for `CrossEngineValidator`
   - Integration test placeholders (to be completed)

### Missing Tests (Guideline M2 Gaps)

1. ❌ **Automated cross-engine comparison tests**

   - Priority: IMMEDIATE (48h blocker)
   - Estimated: 8 hours implementation

2. ❌ **Conservation law property tests**

   - Energy conservation (passive swing)
   - Momentum conservation (free-floating)
   - Priority: Short-term (2 weeks)

3. ❌ **Singularity edge case tests**
   - Test conditioning warnings
   - Test near-singularity behavior
   - Priority: Short-term (2 weeks)

---

## Recommended Engine Selection Guide

### For Forward Simulation

- **General use**: MuJoCo (fast, good contact)
- **High precision**: Drake (RK3, robust)
- **Complex constraints**: Drake (advanced constraint solver)

### For Inverse Dynamics / Analysis

- **Induced acceleration**: MuJoCo, Drake, Pinocchio
- **Counterfactuals (drift-control)**: Any engine in the matrix (all implement ZTCF/ZVCF)
- **Manipulability**: Any (all equivalent)
- **Torque optimization**: Drake (strong optimization integration)

### For Validation

- **Ground truth**: Pendulum models (analytical)
- **Cross-check**: Run on all 3 engines, validate agreement

### For Development/Testing

- **Unit tests**: Pendulum models (fast, deterministic)
- **Integration tests**: MuJoCo (fastest real-time performance)
- **CI/CD**: All engines (ensure cross-compatibility)

---

## Future Enhancements

### Short-Term (2-4 weeks)

- ✅ CrossEngineValidator implementation (Jan 2026) - **DONE**
- ✅ Conditioning warnings (MuJoCo, Drake) - **DONE**
- 🔄 Add conditioning warnings to Pinocchio
- 🔄 Automated cross-engine regression tests
- 🔄 Conservation law property tests

### Medium-Term (6-8 weeks)

- ✅ Counterfactuals in MuJoCo/Drake - DONE (July 2026)
- ✅ Induced acceleration in Drake/Pinocchio - DONE (July 2026)
- Power flow analysis (E3 requirement)
- Segment wrench decomposition (E2 requirement)

### Long-Term (12+ weeks)

- OpenSim integration (Guideline J)
- MyoSuite integration (Guideline K)
- Screw-theoretic kinematics (Guideline C3)
- Advanced visualization layer

---

## Compliance Status

| Guideline Section       | Compliance % | Status       | Notes                                |
| ----------------------- | ------------ | ------------ | ------------------------------------ |
| **B. Modeling**         | 85%          | ✅ Good      | URDF interchange works well          |
| **C. Kinematics**       | 75%          | ⚠️ Partial   | Conditioning warnings added Jan 2026 |
| **D. Dynamics**         | 90%          | ✅ Excellent | All engines have FD/ID               |
| **F. Drift-Control**    | 100%         | ✅ Good      | All six matrix engines; exact at a fixed state, not additive over trajectories |
| **G. Counterfactuals**  | 100%         | ✅ Good      | All six matrix engines (ZTCF/ZVCF)    |
| **H. Induced Accel**    | 50%          | ⚠️ Partial   | MuJoCo, Drake, Pinocchio             |
| **I. Ellipsoids**       | 50%          | ⚠️ Partial   | MuJoCo, Drake, Pinocchio full; pendulum partial |
| **M. Cross-Validation** | 0%           | ❌ Blocked   | 0 live comparisons; the differential receipt is blocked |

**Overall Engine Integration**: Not scored. The capability matrix cells are
`claimed`, not verified, and the cross-engine receipt records 0 comparisons.

---

## Contact

For questions about specific engine capabilities or integration issues:

- See `docs/assessments/Assessment_C_Test_Coverage.md` for the test-coverage assessment
- See `docs/project_design_guidelines.qmd` for requirements
- Reference this matrix in design decisions and capability planning

**Quarterly Review**: This matrix should be updated quarterly per Guideline R2
**Next Review**: April 2026
