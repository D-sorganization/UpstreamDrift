# Scientific Integrity and Bug Audit

Audited commit: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. `origin/main` fetched and equals HEAD. All source citations in this dossier refer to this SHA. Audit date: 2026-12-01 (America/Los_Angeles).

Status: evidence pass complete; native-engine and global CI artifact limitations are recorded below and in dossier 05. Static evidence is not native-runtime qualification; absent SDK results are **unverified in container**. No production code, PRs, or GitHub issues changed.

## Verified Findings

No CRITICAL finding is asserted. The following findings have concrete source paths and triggers. “Reproduced isolated method” means the exact AST function body was extracted without altering it and run with minimal stand-in arguments; it does **not** mean a native OpenSim/Pinocchio simulation passed. No reproduced exception path is evidence of its prevalence in real datasets.

| ID / Severity | Exact Source | Concrete Trigger / Repro | Impact | Minimal Surgical Fix | Evidence Level |
|---|---|---|---|---|---|
| F01 [HIGH] | src/shared/python/physics/ground_reaction_forces.py:551 | extract_grf_from_contacts with no contact samples, contact_body_names=[foot], generalized gravity [10] from a revolute joint | Returns vertical 10 N from a 10 N·m generalized torque. Norm of generalized gravity mixes rotational torque and translational force; coordinate parameterization changes the alleged weight. estimated=True does not repair dimensions. | Remove generalized-force norm estimate. Fail unavailable or explicitly estimate from total body mass and gravity with a static-only provenance flag. | Executed real function: returned [0,0,10], estimated=True. |
| F02 [HIGH] | src/shared/python/physics/ground_reaction_forces.py:526 | A supported contact solver reports physical [0,0,0] during flight, and body names remain configured. | Zero resultant is treated as missing data and replaced with invented static support. No-contact and unsupported-contact states are conflated. | Use capability/availability metadata, not force magnitude. Preserve measured zero and forbid fallback for available airborne records. | Executed same zero-contact fixture; dimensional defect separately F01. |
| F03 [HIGH] | src/engines/physics_engines/opensim/python/perturbation/analyzer.py:471 | Manager construction/integration raises RuntimeError, ValueError, or TypeError. _integrate_step falls back to _integrate_step_euler at line 480. | Fallback applies q += qdot*dt and keeps qdot unchanged, ignoring torque, mass, gravity and acceleration. A resting model remains at rest despite a required nonzero acceleration; successful-looking trajectory can be ballistic kinematic extrapolation. | Propagate a typed integration failure and invalidate the run. Only support a separately named, explicitly selected approximation with real acceleration and error evidence. | Exact fallback body executed with zero initial velocity; q,v remain zero. Native OpenSim unavailable. |
| F04 [HIGH] | src/engines/physics_engines/opensim/python/perturbation/analyzer.py:414 | End-effector native query fails; _fallback_end_effector_position is called at line 429. | Invents a two-link planar arm with 0.5 m links; zeros(2) becomes [0,-1,0], unrelated to loaded full-body geometry. Perturbation end-effector metrics then describe a different model. | Require an explicit model-specific body/station and fail with original exception; never substitute generic planar FK in native engine results. | Isolated method returns [0,-1,0]; native query failure not tested with SDK. |
| F05 [HIGH] | src/engines/physics_engines/opensim/python/perturbation/analyzer.py:450 | realizeVelocity or energy evaluation raises one of the caught errors. | Returns KE=PE=0, indistinguishable from a real zero-energy sample. Energy diagnostics can look perfectly constant when evaluation is unavailable. | Raise an explicit unavailable-energy error or return nullable values with validity masks; prohibit unavailable values in conservation metrics. | Exact method executed against a realization failure and returned (0,0). |
| F06 [HIGH] | src/engines/physics_engines/opensim/python/perturbation/analyzer.py:393 | ForceSet entry is not controllable through setControls or that call raises; loop catches and passes at line 398. | Requested polynomial controls can be silently omitted while run is still packed as an ordinary OpenSimSimResult at line 497. ForceSet indexing is not proof of an actuator mapping. | Resolve and validate actuator names/types before stepping; fail on an unapplied required control and store actual applied-control trace. | Static exception-path verification; native actuator behavior unverified in container. |
| F07 [MEDIUM] | src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:123 | _require_vector receives correctly sized [NaN]; set_control delegates at line 413. step accepts NaN or +Inf dt because line 236 only checks <=0. | NaN controls and nonfinite timesteps cross the public simulation boundary and can poison engine state before a downstream postcondition catches output. | Require np.isfinite for controls, q/v/qacc and dt; enforce valid configuration/quaternion through the engine manifold contract. Add input tests, not SDK mocks claiming scientific validity. | Exact _require_vector body accepted [NaN]. Native Pinocchio unavailable; timestep bypass statically verified. |
| F08 [MEDIUM] | src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:459 | Query contacts without injected ContactSample records; API endpoint directly serializes result at src/api/routes/physics.py:322. | Unsupported contact data becomes [0,0,0] in the response. Engine correctly declares CapabilityLevel.NONE at line 155, but the API path does not use it before publishing contact values. | Return explicit unavailable contact metadata/null and make API/recorders honor capabilities; reserve numeric zero for a valid solver result. | Static end-to-end source path; native API request unverified. |
| F09 [MEDIUM → interoperability caveat] | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_both.xml:2` | Loading raw bilateral XML directly raises duplicate default-class error. | **Corrected by Astra:** product grip-lab adapter preprocesses/namespaces this scene (`src/engines/physics_engines/mujoco/python/grip_lab_adapter.py:295`); native public builder compiles and steps. This is not a broken bilateral lab. | Preserve working preprocessing; improve raw-asset contract only if direct third-party loading is supported. Do not dispatch a hand-model repair from this raw-file probe alone. | Native raw failure and successful public prepared-scene load both reproduced; hand-model hold remains. |
| F10 [MEDIUM] | tests/conftest.py:246 | Run selected GUI glyph tests with Qt absent: root conftest installs MagicMock Qt; tests execute pixel/type assertions against mocks. | Broad audit run produced five failures (882 passed) rather than clean optional skips. Mock-based imports conceal SDK absence and create misleading graphics assertions. | At real-render test boundaries require actual Qt classes or explicit skip; keep protocol mocks confined to tests which assert mocked behavior. | Observed failing test IDs and outcomes in dossier 04; rerun with real Qt separately. |

## Reproduction Details and Scope

`/workspace/venvs/audit/bin/python /tmp/audit_probe.py` initially exited **1** because `/tmp` was the script import root and `src` was absent. With `PYTHONPATH=.:vendor/ud-tools/src` the same script exited **0** after the Tools submodule was initialized. Its method extraction uses `ast.parse`, selects `OpenSimPerturbationAnalyzer` / `PinocchioPhysicsEngine`, compiles the unchanged method node with future annotations, and executes with NumPy/contextlib. Observed outputs: Euler fallback q=0,v=0; failed energy query (0,0); generic end-effector [0,-1,0]; nonfinite vector [nan] accepted.

The script also tried a 6-component wrench in `ZTCFReaction.forces` and observed two returned components (`src/shared/python/biomechanics/ztcf.py:114`). **Not filed as a finding**: the producer at `src/shared/python/biomechanics/ztcf.py:533` is planar with a 3-column wrench; no verified 3D consumer was found. A synthetic unsupported input alone is not a scientific bug.

Actual legacy GRF repro (working directory repository root):

```sh
PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/upstream/bin/python - <<'PY'
import numpy as np
from src.shared.python.physics.ground_reaction_forces import extract_grf_from_contacts
class Engine:
    def compute_contact_forces(self): return np.zeros(3)
    def compute_gravity_forces(self): return np.array([10.])
    def get_time(self): return 0.
r = extract_grf_from_contacts(Engine(), ['foot'])
print(r.force, r.estimated)
PY
```

Exit **0**, output `[0. 0. 10.] True`. The test double specifies a supported zero-contact response; it does not pretend to be native contact physics.

## Guardrails That Already Work / Rejected Allegations

- Exact pointwise ZTCF/ZVCF definitions and non-additive integrated-trajectory warning exist (`src/shared/python/simulation_backends/ztcf_zvcf.py:14`). No verified norm-share force split was found in that strict module; the triage index is not evidence of one.
- The old single-pendulum force helper emits deprecation and explains its nonphysical legacy diagnostic (`src/shared/python/biomechanics/ztcf.py:221`); it is not silently certified as a joint reaction.
- Vertical plate shear is deliberately NaN/unobserved (`src/shared/python/force_plates/conversion.py:1`), and OpenSim grip wrenches are explicitly unavailable (`src/engines/physics_engines/opensim/python/opensim_force_torque.py:180`). Do not replace either with zeros.
- Render workers use `subprocess.run` with timeout and `TemporaryDirectory` (`src/tools/native_viewer_export/backends/_subprocess.py:171`, `src/tools/native_viewer_export/backends/_subprocess.py:215`); no demonstrated file-handle/process leak was established in this path. Descendant termination on timeout remains a test candidate, not a verified leak.
- No native Qt teardown hang, CLI-flag breakage, unnormalized native quaternion trajectory, or energy/momentum violation was reproduced beyond the explicit fallback defects above. Unseeded RNG matches below require caller/context review before filing.

## Isolated Probe Source

Exact `/tmp/audit_probe.py` contents below. Run from the repository root with `PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/audit/bin/python /tmp/audit_probe.py` (exit 0 after initialization). SDK presence is for this small audit environment, not the later Qt-equipped upstream environment. The unsupported 3D `ZTCFReaction` experiment is explicitly excluded from findings above.

```python
import ast,contextlib,types,importlib.util
import numpy as np
from pathlib import Path

def method(path,cls,name):
 tree=ast.parse(Path(path).read_text()); c=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls);n=next(n for n in c.body if isinstance(n,ast.FunctionDef) and n.name==name)
 module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),n],type_ignores=[]);ns={'np':np,'contextlib':contextlib};exec(compile(ast.fix_missing_locations(module),path,'exec'),ns);return ns[name]
p='src/engines/physics_engines/opensim/python/perturbation/analyzer.py';cls='OpenSimPerturbationAnalyzer'
fn=method(p,cls,'_integrate_step_euler')
class Coordinate:
 def setValue(self,state,v): state['q']=v
 def setSpeedValue(self,state,v):state['v']=v
class Coordinates:
 def get(self,k):return Coordinate()
s={};fn(None,Coordinates(),s,np.array([0.]),np.array([0.]),.01);print('Euler fallback at rest:',s,'(no torque/acceleration input)')
print('Failed energy query:',method(p,cls,'_read_energy')(None,types.SimpleNamespace(realizeVelocity=lambda _: (_ for _ in ()).throw(RuntimeError('unavailable'))),None))
print('Invented EE:',method(p,cls,'_fallback_end_effector_position')(None,np.zeros(2)))
p='src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py';print('Pinocchio accepts NaN:',method(p,'PinocchioPhysicsEngine','_require_vector')(None,'tau',np.array([np.nan]),1))
from src.shared.python.biomechanics.ztcf import ZTCFReaction
print('3D reaction force slice:', ZTCFReaction(wrench=np.array([[1.,2.,3.,4.,5.,6.]])).forces)
for name in ['mujoco','pinocchio','pydrake','opensim','myosuite','jaxsim','PyQt6']:
 print('SDK',name,'present' if importlib.util.find_spec(name) else 'unavailable: unverified in container')
```

## Independent Native Engine and Recorder Review

Audited production source SHA: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. Read-only review; no source, tests, model assets, Git state or GitHub state changed by this reviewer. Notes written only under `/tmp`. Current docs commits may have advanced HEAD while the production source remains at this audited SHA.

### Main Conclusion

The first pass established that MuJoCo loads and renders, but missed a core **working-model → recorder → scientific-analysis** failure. The native model can be executable while its generic analysis path is unusable or scientifically wrong. The highest priority is a typed separation between actuator commands (`nu`), generalized forces (`nv`) and configurations (`nq`), together with a side-effect-free analysis contract. Existing GRF fixes alone would leave these defects intact.

### Executed Native Evidence

Exact command, cwd `/workspace/UpstreamDrift`:

```sh
PYTHONPATH=.:vendor/ud-tools/src MUJOCO_GL=egl XDG_CACHE_HOME=/workspace/cache MPLCONFIGDIR=/tmp/upstream-engine-mpl /workspace/venvs/upstream/bin/python /tmp/upstream_engine_native_review.py > /tmp/upstream_engine_native_review.log 2>&1
```

Exit **0**; script assertions confirm the observed current faulty behavior, not desired behavior. No SDK mocks or AST method extraction; actual `MuJoCoPhysicsEngine`, MuJoCo SDK, `GenericPhysicsRecorder`, and `extract_grf_from_contacts`. Script and log are available to the parent for embedding into dossiers.

```text
NATIVE_DIMENSIONS 50 49 43
POSTHOC_DIMENSION_FAILURE Control vector size mismatch: got 49, expected 43
RECORDING_DIMENSION_FAILURE could not broadcast input array from shape (43,) into shape (49,)
NATIVE_ACTUATION [1.0] [5.0] true_control_acceleration [14.468835484819024] recorder_zvcf [2.893767096963805]
F01_NATIVE_GRAVITY_TORQUE [4.905] legacy_reported_grf [0.0, 0.0, 4.905] estimated True
F02_NATIVE_AIRBORNE native_contacts 0 solver_force [0.0, 0.0, 0.0] legacy_force [0.0, 0.0, 9.81] estimated True
NATIVE_STATIC_GROUND nested False contacts 1 native_normal_n 9.810000001625012 wrapper_grf [0.0, 0.0, 9.810000001625012]
NATIVE_STATIC_GROUND nested True contacts 1 native_normal_n 9.810000001625012 wrapper_grf [0.0, 0.0, 0.0]
PROBE_COMPLETE
```

Second exact command, same cwd:

```sh
PYTHONPATH=.:vendor/ud-tools/src MUJOCO_GL=egl XDG_CACHE_HOME=/workspace/cache MPLCONFIGDIR=/tmp/upstream-engine-mpl /workspace/venvs/upstream/bin/python /tmp/upstream_engine_posthoc_review.py > /tmp/upstream_engine_posthoc_review.log 2>&1
```

Exit **0**; actual native damped 1-DOF model, gear=1, no transmission-dimension issue in this separate probe:

```text
NATIVE_GRAVITY_ONLY [-6.804931389624552] DRIFT [-10.856205325373882] POSTHOC_REPORTED_GRAVITY [[-10.856205325373882]]
NATIVE_STATE_BEFORE_POSTHOC [[0.9], [0.8], [0.6]] AFTER [[0.5], [0.7], [1.0]]
PROBE_COMPLETE
```

### New Verified Findings

#### E01 [HIGH] Generic Recorder Cannot Record Valid Actuator Commands on Current Golfer

- Production source: `src/shared/python/dashboard/recorder.py:215` allocates `joint_torques` with `nv` columns. There is a parallel inherited implementation at `src/shared/python/dashboard/_recorder_buffers.py:141`; concrete class implementation is effective for this method.
- Entry/caller: API simulation accepts actuator inputs then calls `engine.set_control(torques)` at `src/api/services/simulation_service.py:569`, `engine.step(dt_step)` at line 571, `recorder.record_step(control_input=torques)` at line 572.
- Recorder ingestion: `src/shared/python/dashboard/_recorder_recording.py:40` treats the command as `tau`; `_store_basic_data` writes it into the nv-column buffer at line 177.
- Native model: `src/engines/physics_engines/mujoco/models/generated/golfer.xml:1`, nq=50, nv=49, nu=43.
- Trigger/reproduction: load that actual model, start recorder, `record_step(control_input=np.zeros(engine.model.nu))`.
- Observed: `ValueError: could not broadcast input array from shape (43,) into shape (49,)`.
- Complementary failure: recording without explicit control creates nv-sized zero commands (`src/shared/python/dashboard/_recorder_recording.py:40`), then `compute_analysis_post_hoc` calls `set_control(tau)` (`src/shared/python/dashboard/_recorder_analysis.py:43`), which correctly validates nu in native engine (`src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:323`). Observed `Control vector size mismatch: got 49, expected 43`.
- Impact: current model is natively runnable but generic recording of legal actuator controls is broken; default recorded motion cannot be post-hoc analyzed by this route. Small fully actuated equal-dimension mocks hide the mismatch.
- Surgical fix: separate `actuator_controls` (nu) from `generalized_forces` (nv), record both explicitly, use engine transmission mapping/native actuator-force outputs at each state rather than padding/truncating. Playback/state restoration must retain command vector separately.
- Acceptance: native current golfer (50/49/43) record/passive and controlled loops, serialize/reload, compute ZTCF/ZVCF; explicit dimension schema enforced across API and desktop. Do not “fix” by assuming a six-coordinate offset; tendon/muscle/underactuated mappings are not index padding.

#### E02 [HIGH] Even Equal-Dimension Models Have Incorrect Scientific ZVCF Under Nonunit Transmission

- Source path: `src/shared/python/dashboard/_recorder_recording.py:40` assigns actuator input to `tau`; `src/shared/python/dashboard/_recorder_analysis.py:50` passes stored input as generalized force to `compute_control_acceleration_at_state`; `src/shared/python/dashboard/_recorder_analysis.py:56` does same for control acceleration.
- Native engine contract: `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:713` defines tau as generalized force (nv); main method applies it through `qfrc_applied` at line 747, bypassing actuator gear. This is correct for its declared generalized-force input, incorrect for the recorder's actuator-command input.
- Trigger: a legitimate one-joint native MuJoCo motor with `gear="5"`, ctrl=[1].
- Observed: SDK qfrc_actuator=[5]; native actual acceleration increment =14.468835484819024. Recorder alleged ZVCF/control =2.893767096963805, exactly **five times too small**. nu=nv=1, so dimension-only validation cannot detect it.
- Related public method: `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:341` calls `data.ctrl` “applied joint torques”; motor gear/gain/tendon/muscle transmission means this name is not generally true.
- Impact: scientifically wrong force attribution and downstream plots without any exception, even in models that appear fully supported.
- Fix: same typed boundary as E01, but acceptance must independently verify transmission physics. Compute actual generalized actuator force at the recorded activation/control state. A nonlinear actuator also needs activation state and force-length/velocity effects; do not assume `tau = ctrl`.
- Acceptance: native gear=1,5 and tendon/nonlinear actuator fixtures; recorded generalized forces match native qfrc_actuator; additive pointwise acceleration reconstruction holds under declared external/contact terms. Preserve distinction between joint-space effort and actuator command.

#### E03 [HIGH] MuJoCo GRF Query Silently Drops Contact With Anchored Nonworld Body

- Source: `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:848` and line 851 recognize ground only if geom body id exactly 0.
- Trigger: put otherwise identical native plane geometry under `<body name="static_ground">` with no joint. It is immovable/welded to world but receives a nonzero body id.
- Observed: after 1,000 native steps, both variants have one contact and raw native contact normal 9.810000001625012 N for a 1kg sphere. World-attached plane reports [0,0,9.81]; anchored-body plane reports [0,0,0].
- Impact: imported/bundled static ground represented as an ordinary anchored body loses GRF; generic API/recording reads wrong zero. This compounds F02: richer solver results may be misclassified as missing and replaced by fabricated static weight.
- Fix: qualify the anchored-body set and boundary of the analyzed system; include contacts across moving-system/anchored-ground boundary, preserve sign, exclude internal moving-body contacts. Account for mocap/kinematic support explicitly.
- Acceptance: world-floor and welded-static-floor equivalence, both geom orderings, friction/shear, body-body self-contact exclusion, multi-foot decomposition; native sign and aggregate/reaction balance.
- Cross-engine architecture clue: Drake richer provider already finds anchored bodies using `GetBodiesWeldedTo` (`src/engines/physics_engines/drake/python/drake_force_torque.py:298`), while its legacy aggregate sums all nonworld CONTACT wrenches (`src/engines/physics_engines/drake/python/drake_physics_engine.py:550`, `src/engines/physics_engines/drake/python/drake_force_torque.py:273`). Possible analogous cancellation with nonworld welded floor is a **static candidate**, not native-reproduced because Drake unavailable.

#### E04 [HIGH] Post-Hoc “Gravity” Series Includes Velocity/Passive Drift

- Source: `src/shared/python/dashboard/_recorder_analysis.py:53` computes drift at recorded (q,v); lines 65–67 assign that exact array to the `gravity` series; lines 69–71 publish it again as `drift`.
- Capability gate compounds error: `src/shared/python/analysis/orchestrator.py:61` maps `gravity` to `compute_drift_acceleration` instead of gravity-only acceleration.
- Native reproduction: real one-joint pendulum with damping=2, q=.5 rad, v=.7 rad/s. Native gravity-only acceleration −6.804931389624552; drift −10.856205325373882; published “gravity” equals drift −10.856205325373882.
- Impact: gravity plots/induced-acceleration API confound velocity-dependent damping/Coriolis with gravity, defeating scientific attribution while numeric values remain finite.
- Fix: compute declared gravity-only diagnostic per q using the existing `compute_gravity_only_acceleration` route with appropriate control/passive semantics, or rename unsupported legacy channel explicitly. Define whether passive elasticity is included; zero velocity alone does not isolate pure gravity in arbitrary musculoskeletal models.
- Acceptance: damped pendulum with multiple velocities at fixed q has constant gravity channel, changing drift channel; gravity/velocity/passive/control decomposition reconstructs only quantities whose definition is guaranteed.

#### E05 [MEDIUM] Post-Hoc Analysis Mutates the Caller’s Live Simulation State and Controls

- Source: `src/shared/python/dashboard/_recorder_analysis.py:42` and line 43 overwrite engine state/control for each recorded frame; method ends at line 82 without snapshot/finally restore.
- Actual GUI caller: `src/shared/python/dashboard/window.py:474` stops the simulation runner and invokes the same recorder at line 486. It does not clone or restore engine state. Stop-before-analysis avoids concurrent stepping but does not make resumption safe.
- Native observed state before analysis q=.9,v=.8,ctrl=.6; after analysis q=.5,v=.7,ctrl=1 (the recorded frame). The native engine's counterfactual methods individually restore their temporary state; that does not restore the recorder's initial top-level mutation.
- Impact: inspection changes later resumed dynamics, potentially mismatches current simulation time with replayed state; on an exception, caller can be left halfway through the recording.
- Fix: use a private analysis engine/data clone or snapshot/full-state restoration in `finally`, including controls, external loads, activation states and time (not just q/v).
- Acceptance: native state/control/time/activation equality before/after success and injected failure; repeated calls deterministic; recorded arrays unchanged. No UI “Stop” action is a substitute for this contract.

### Strengthening Existing Findings

F01 and F02 are now reproduced with actual native MuJoCo engine/model, not only a fake-engine stand-in:

- F01 one-kilogram revolute pendulum at horizontal pose yields generalized gravity torque 4.905 N m, which extractor reports as 4.905 N vertical “GRF”; actual body weight is 9.81 N and there are no contact samples. Source `src/shared/python/physics/ground_reaction_forces.py:551` dimensional defect remains.
- F02 one-kilogram free sphere above a floor has ncon=0 and solver contact [0,0,0]; extractor reports [0,0,9.81], estimated=True. Source `src/shared/python/physics/ground_reaction_forces.py:526` availability/value conflation remains.
- Existing OpenSim perturbation fallback findings remain source-valid, but they concern a dedicated `perturbation/analyzer.py` path, not all OpenSim dynamics. Main `opensim_physics_engine.py` is a different adapter with real state/control/reaction functionality; avoid saying OpenSim as a whole is synthetic.

### Deprecated / Stranded Engine Contract Seams

#### E06 [MEDIUM] Drake and OpenSim Legacy `compute_zvcf` Overrides Miss Current Deprecation Contract

- Normative base contract at `src/shared/python/engine_core/_dynamics_interface.py:301` explicitly says old `compute_zvcf(q)` is deprecated gravity-only, must emit `DeprecationWarning`, and new code must use control acceleration at state (line 313).
- MuJoCo wrapper `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:991` and Pinocchio `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:667` delegate through shared deprecation helper.
- Drake `src/engines/physics_engines/drake/python/drake_physics_engine.py:713` and OpenSim `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:1020` instead retain old ZVCF naming/docstrings and compute zero-velocity zero-control gravity/passive acceleration without a warning.
- No production direct `.compute_zvcf(...)` call site was found by `rg -n '\.compute_zvcf\(' src`; modern recorder uses `compute_control_acceleration_at_state`. Therefore this is public/API/extension migration risk and contradictory supported interface, **not a reproduced current internal ZVCF plot bug**. Native conformance tests still explicitly call the old route (`tests/integration/cross_engine/test_opensim_engine_dynamics_parity.py:269`).
- Fix: consistent deprecated shim + explicit gravity-only route + warnings tests; preserve numeric backward compatibility for one declared migration release.

#### E07 [HIGH, Static Contract Mismatch / Native Unverified] OpenSim `set_control` Does Not Persist Through Generic Step

- `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:363` candidly documents that Manager recomputes controls from model controllers, so a set_control command does not persist across step unless model carries a reproducing controller.
- Generic API loop unconditionally uses set_control followed by step (`src/api/services/simulation_service.py:569`/571), and OpenSim capability metadata declares `forward_sim=FULL` (`src/engines/physics_engines/opensim/python/opensim_physics_engine.py:124`) without a machine-readable persistent-control constraint. Instantaneous force sampling can work while commanded rollout does not.
- Existing integration test checks instantaneous state/control force equivalence (`tests/integration/cross_engine/test_opensim_engine_state_control_parity.py:95`), not preservation across integrated steps.
- Native OpenSim unavailable, so **unverified in container**; this is verified documented source-level mismatch, not a claimed new native test failure.
- Fix: an actual controller bridge for generic commands or capability gating that refuses unsupported commanded rollout. Acceptance must step with nonzero varying commands on a real model and compare trajectory/applied control trace; static `sample(state)` is insufficient.

### What Works and Why the Architecture Is Easy to Misread

| Layer | Working Evidence / Contract | Important Boundaries |
|---|---|---|
| Native MuJoCo wrapper | Real load, forward, step, contact force, pointwise control/dynamics exercised in probes | Working SDK/model does not imply generic recorder works; nu/nv and ground-boundary assumptions break downstream. |
| Rich MuJoCo force/reaction provider | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:394` caches source with scratch MjData; native counterfactual restores state in finally at `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:928` | Preserve this isolation; generic recorder currently defeats it at outer layer. |
| Shared constrained counterfactual primitives | `src/shared/python/simulation_backends/constrained_ztcf_zvcf.py:143` solves drift/control separately at fixed state; avoids old norm-share shortcut | This scientific protocol path is separate from generic dashboard's actuator-command ingestion. Do not label the whole ZTCF implementation wrong because a UI adapter uses wrong inputs. |
| Ground-reaction observability pipeline | Rich `biomechanics.ground_reaction` and per-engine overlay sources preserve per-foot contacts and unavailable CoP | Legacy `compute_contact_forces` aggregate and `extract_grf_from_contacts` still run alongside it and can disagree. Migrate consumers based on path trace, not deletion by filename. |
| OpenSim main adapter | Real MatterSubsystem mass matrix, native inverse dynamics, state ordering, analytic Jacobians (`src/engines/physics_engines/opensim/python/opensim_physics_engine.py:445`,503,527) | Native runtime unverified here; controls, passive muscle state and standalone perturbation helper semantics differ. |
| Legacy engine counterfactual API | Base shim defines explicit migration from old gravity-only name to new control ZVCF | Two engine overrides have not completed warning/doc migration, and regression tests preserve old semantics. |

### Roadmap Corrections

1. Add a top-tier typed command/force schema initiative covering E01/E02 before adding more overlays or making generic simulator readiness claims. It is a multi-PR boundary change, not padding six floating-base values.
2. Add E03 to existing GRF work: fixing the extractor will not correct wrong aggregate engine results with nested static ground.
3. Add E04/E05 as bounded scientifically meaningful fixes in dashboard analysis, with actual native fixtures rather than size-only refactoring of dashboards.
4. Add cross-engine “instantaneous sampling vs integrated commanded rollout vs prescribed replay” capability distinction, especially E07. Current scope labels such as runnable/full obscure this.
5. Preserve current exact pointwise constrained solver and explicit unavailable shear/grip behavior; no false “missing everything” rewrite.

### Verification Limits

No OpenSim, Drake, Pinocchio, MyoSuite or Simscape native run executed by this reviewer. All comments about those SDK-specific runtime effects are explicitly static or unverified. No full test-suite execution claimed; targeted native probes are fully specified and their outputs preserved. Repro assertions deliberately encode current defects to prove observations; they are not recommended regression tests for desired behavior. No production files were modified.


### Native Reproduction Sources Retained in This Dossier

Exact `/tmp/upstream_engine_native_review.py` source (commands and exit codes above; primary reviewer independently reran the first and confirmed exit 0):

```python
"""Read-only native audit probes; assert observed current behavior, not desired behavior."""
import numpy as np
import mujoco
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import MuJoCoPhysicsEngine
from src.shared.python.dashboard.recorder import GenericPhysicsRecorder
from src.shared.python.physics.ground_reaction_forces import extract_grf_from_contacts

def engine(xml):
 e=MuJoCoPhysicsEngine();e.load_from_string(xml);return e

# Distinct command/generalized-force dimensions in current flagship asset.
e=MuJoCoPhysicsEngine();e.load_from_path('src/engines/physics_engines/mujoco/models/generated/golfer.xml')
print('NATIVE_DIMENSIONS',e.model.nq,e.model.nv,e.model.nu)
r=GenericPhysicsRecorder(e,max_samples=5,initial_capacity=2);r.start();r.record_step();r.stop()
try:r.compute_analysis_post_hoc()
except ValueError as x: print('POSTHOC_DIMENSION_FAILURE',str(x))
else:raise AssertionError('Expected nv/nu mismatch no longer reproduced')
r=GenericPhysicsRecorder(e,max_samples=5,initial_capacity=2);r.start()
try:r.record_step(control_input=np.zeros(e.model.nu))
except ValueError as x:print('RECORDING_DIMENSION_FAILURE',str(x))
else:raise AssertionError('Expected broadcast mismatch no longer reproduced')

# Same dimensions do not mean actuator command equals generalized force.
xml='<mujoco><worldbody><body name="foot"><joint name="hinge" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/></body></worldbody><actuator><motor joint="hinge" gear="5"/></actuator></mujoco>'
e=engine(xml);e.set_control(np.array([1.]));e.forward()
actual=e.data.qacc.copy()-e.compute_drift_acceleration()
r=GenericPhysicsRecorder(e,max_samples=5,initial_capacity=2);r.start();r.record_step(control_input=np.array([1.]));r.stop();r.compute_analysis_post_hoc()
reported=r.data['counterfactuals']['zvcf'][1][0]
print('NATIVE_ACTUATION',e.data.ctrl.tolist(),e.data.qfrc_actuator.tolist(),'true_control_acceleration',actual.tolist(),'recorder_zvcf',reported.tolist())
np.testing.assert_allclose(actual,5*reported)

# F01: native generalized revolute gravity torque is not world support weight.
e.set_state(np.array([np.pi/2]),np.array([0.]));e.set_control(np.array([0.]));e.forward()
g=e.compute_gravity_forces();grf=extract_grf_from_contacts(e,['foot'])
print('F01_NATIVE_GRAVITY_TORQUE',g.tolist(),'legacy_reported_grf',grf.force.tolist(),'estimated',grf.estimated)
assert e.model.nv==1 and e.model.body_mass.sum()==1
np.testing.assert_allclose(abs(g[0]),4.905,atol=1e-7)
np.testing.assert_allclose(grf.force,[0.,0.,4.905],atol=1e-7)

# F02: airborne sphere has an available contact result of exactly zero.
e=engine('<mujoco><worldbody><geom type="plane" size="2 2 .1"/><body name="foot" pos="0 0 2"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
assert e.data.ncon==0
np.testing.assert_allclose(e.compute_contact_forces(),np.zeros(3))
grf=extract_grf_from_contacts(e,['foot'])
print('F02_NATIVE_AIRBORNE','native_contacts',e.data.ncon,'solver_force',e.compute_contact_forces().tolist(),'legacy_force',grf.force.tolist(),'estimated',grf.estimated)
np.testing.assert_allclose(grf.force,[0.,0.,9.81],atol=1e-7)

# Static ground geometry nested under an immovable body is a legal native model.
for nested in [False,True]:
 floor='<geom name="floor" type="plane" size="2 2 .1"/>'
 if nested:floor='<body name="static_ground">'+floor+'</body>'
 e=engine('<mujoco><option timestep="0.002"/><worldbody>'+floor+'<body name="ball" pos="0 0 .15"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
 for _ in range(1000):e.step()
 raw=np.zeros(6);mujoco.mj_contactForce(e.model,e.data,0,raw)
 print('NATIVE_STATIC_GROUND','nested',nested,'contacts',e.data.ncon,'native_normal_n',raw[0],'wrapper_grf',e.compute_contact_forces().tolist())
 assert e.data.ncon==1
 np.testing.assert_allclose(raw[0],9.81,atol=1e-6)
 np.testing.assert_allclose(e.compute_contact_forces(),[0.,0.,0.] if nested else [0.,0.,9.81],atol=1e-6)
print('PROBE_COMPLETE')
```

Exact `/tmp/upstream_engine_posthoc_review.py` source (commands and exit codes above; primary reviewer independently reran the first and confirmed exit 0):

```python
import numpy as np
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import MuJoCoPhysicsEngine
from src.shared.python.dashboard.recorder import GenericPhysicsRecorder
xml='<mujoco><worldbody><body><joint name="hinge" type="hinge" axis="0 1 0" damping="2"/><geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/></body></worldbody><actuator><motor joint="hinge"/></actuator></mujoco>'
e=MuJoCoPhysicsEngine();e.load_from_string(xml);e.set_state(np.array([.5]),np.array([.7]));e.set_control(np.array([1.]));e.forward();gravity=e.compute_gravity_only_acceleration(np.array([.5]));drift=e.compute_drift_acceleration()
r=GenericPhysicsRecorder(e,max_samples=5,initial_capacity=2);r.start();r.record_step(control_input=np.array([1.]));r.stop()
e.set_state(np.array([.9]),np.array([.8]));e.set_control(np.array([.6]));before=(*e.get_state(),e.data.ctrl.copy());r.compute_analysis_post_hoc();after=(*e.get_state(),e.data.ctrl.copy())
print('NATIVE_GRAVITY_ONLY',gravity.tolist(),'DRIFT',drift.tolist(),'POSTHOC_REPORTED_GRAVITY',r.data['induced_accelerations']['gravity'][1].tolist())
print('NATIVE_STATE_BEFORE_POSTHOC',[x.tolist() for x in before],'AFTER',[x.tolist() for x in after])
np.testing.assert_allclose(r.data['induced_accelerations']['gravity'][1][0],drift)
assert not np.allclose(gravity,drift)
assert not all(np.array_equal(x,y) for x,y in zip(before,after))
print('PROBE_COMPLETE')
```


## Independent Astra Review of the UpstreamDrift Audit

**Scope.** Production source, configuration and tests at `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. I inspected the initial five dossier files, root AGENTS.md and CLAUDE.md, source entry points and consumers, and the test assertions. This review used no repository writes or GitHub operations. Other participants checkpointed the dossiers during the review. A comparison with the pinned SHA at documentation checkpoint `7a7d7249268355cf05124d0b7c378d4d3b85c0d4` showed changes only to the five dossier files. Production line numbers below refer to the pinned SHA. The supplied open-issue snapshots describe issue state at retrieval, independent of source state at the pinned SHA.

### Disposition of the Initial Ten Findings

| Initial ID | Verdict | Evidence and necessary correction |
|---|---|---|
| F01 | Confirmed, native | Shipped 1 kg, 1 m horizontal hinged pendulum has no ground contact and a 0.5 m center-of-mass arm (`src/engines/physics_engines/mujoco/models/simple_pendulum.xml:6`). Native MuJoCo 3.17.0 returns generalized gravity −4.903325 N·m for the hinge. The legacy helper publishes +4.903325 N vertical. `src/shared/python/physics/ground_reaction_forces.py:551`, `:557`; the helper documents its deprecated scope at `:504`. A search of tracked Python under src and scripts located the definition, with direct calls in tests only. External callers remain possible. Do not project this failure onto all dashboard GRF data. |
| F02 | Confirmed, native | On that same fixture the engine reports ncon=0 and contact [0,0,0]. Native MuJoCo processes only world/system pairs at `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:848`; the legacy magnitude check at `src/shared/python/physics/ground_reaction_forces.py:526` reclassifies the true zero. The observed estimated=True and CoP=None correctly signal some limitations. Existing tests explicitly require a fallback on numeric zero at `tests/unit/test_ground_reaction_forces.py:304` and `tests/unit/physics/test_cop_consolidation.py:134`. Change the legacy compatibility tests deliberately. The hinged pendulum is supported at its pivot, with no *ground contact*. The source defect concerns ground reaction, not the pivot constraint force. |
| F03 | Confirmed conditional | `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:375`, `:471`, `:489`. For RuntimeError, ValueError or TypeError, or manager None, the fallback advances q with previous qdot and leaves qdot unchanged. An AttributeError from a missing SDK method propagates. No native prevalence or result from a supported OpenSim release established by this reviewer. Other in-tree OpenSim code uses Manager(model), initialize(state), integrate(time) at `src/engines/physics_engines/opensim/python/motion_matching/simulate.py:431` and `src/engines/physics_engines/opensim/python/tour_matching/native_scalar_replay.py:57`. Use its state-ownership and controller conventions for the native repair. |
| F04 | Confirmed, and named success path also wrong | Generic fallback vector seen in original probe. Regardless of fallback, constructor preserves a requested name at `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:281` and query selects only last body by index at `:421`. Independent call to the imported method with two deterministic body stations returned the *second* position [7,8,9] despite requested first [1,2,3]. Test the override on native multi-body model and reject missing names upfront. |
| F05 | Confirmed conditional | `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:450` returns (0,0) on the three named exceptions. Actual mandatory metric is final total energy `src/shared/python/perturbation/perturbation_base.py:374`; the stored time series can also mimic conservation. No inference about rate of failure or a measured conservation violation. |
| F06 | Confirmed conditional, narrow trigger | `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:331`, `:365`, `:397`. ForceSet count drives control rows. Missing excess coefficient rows are padded, surplus coefficient sets are ignored. A Force object completely lacking setControls raises AttributeError, which the except clause does **not** catch. The silent omission is for the listed exceptions raised within the loop. Whether default controls applied after initSystem actuate a specific supported OpenSim release needs a native test. |
| F07 | Confirmed boundary, native trajectory unverified | `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:123`, `:236`, `:396`, `:413`, `:433`. A correctly sized NaN array passes shape-only checks; invalid dt bypasses a sign-only guard. set_state checks len(q)/len(v), copies and calls forward. A finite-output contract on inverse dynamics checks after native evaluation and does not repair inputs. Test 2-D shape and atomic failed updates as well as nonfinite values. Quaternion normalization is a separate model-specific manifold requirement. |
| F08 | Confirmed legacy API; preserve working canonical path | `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:155`, `:459`, `:469`; `src/api/routes/physics.py:320`, `:343`. External samples can provide actual numerical forces despite NONE for the intrinsic solver: check per-sample provenance before capability gating. The response already accepts null at `src/api/models/responses.py:288`. The newer dashboard GroundReactionSeries marks missing/partial series unavailable at `src/shared/python/dashboard/_recorder_ground_reaction.py:53`, `:73`. Keep legacy aggregate analysis distinct from that path. |
| F09 | Raw asset confirmed; user path **passes** | Raw native MjModel.from_xml_path of shadow_hand/scene_both.xml encounters duplicate default classes. Both actual desktop tab and lab build prepare the XML first (`src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/grip_modelling_tab.py:318`, `src/engines/physics_engines/mujoco/python/grip_lab_adapter.py:295`, `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_grip_modelling_xml.py:381`). Independent native compile, forward, step of build_grip_lab_mjcf('mujoco_shadow_hand_lab') passed with nq=69, nv=66, nu=40, t=.002 s. Reclassify as standalone asset interoperability, remove high-priority product repair and keep hand-owner hold. This proves neither forces nor skin appearance. |
| F10 | Confirmed historical environment, scope the failures | Historical failing log /tmp/upstream-audit-expanded.log lines 304–308 lists four QPainter tests and one plot-widget test. Original successful rerun has real Qt. `tests/conftest.py:246` installs substitutes in the missing-Qt mode. Gate real-pixel assertions on real Qt and test both modes; mock-based protocol unit tests can remain. No order-dependent failure demonstrated here. |

### Additional Findings Beyond the Initial Audit

1. **High — A native MuJoCo perturbation result mixes sampling instants.** `src/engines/physics_engines/mujoco/python/perturbation/analyzer.py:283` steps, then saves stepped time, qpos, qvel and cached body xpos at line 288. For a 1 kg slide joint along +X with 1 N constant force, 0.1 s Euler step and no gravity, recorded (t, q, body X) rows were (0.1,.01,0), (.2,.03,.01), (.3,.06,.03), (.4,.10,.06). Evaluating FK from the same recorded final q/v yields X=.10 m. The apparent 4 cm endpoint loss belongs entirely to sampling. End-effector finite differences and peak/final speeds use these positions. Kinetic energy at the last sample in this fixture was the correct .08 J; the test does not establish an error in *all* energy channels. Require current-state observables at every sample and verify them against independently recomputed FK. Define whether t=0 and requested t_end are included. This finding is independent of OpenSim availability.
2. **High — Identical native profiles can receive a perfect-confidence winner; missing records can produce the same verdict.** `src/shared/python/perturbation/perturbation_base.py:589` replaces empty comparison samples with [0.0]; lines 611–615 award each tie to B; line 630 uses 1 minus the median p-value followed by min/max. In the installed SciPy 1.18.1, tied constant samples yield NaN Mann–Whitney p-values. Python min(1.,NaN) returns 1.0. A real two-trial MuJoCo comparison of the very same polynomial with zero noise yields B in all five metrics, confidence=1.0. With injected trial failures (nominals still execute natively), min_success_rate=1 and raise_on_partial_results=True, all five means are 0 for A and B, no samples completed, yet winner B/1.0; run_batch returns success_rate=0, failures=[]. Source `:529`, `:533`, `:587`; config at `src/shared/python/perturbation/config.py:56`. The winner bug is deterministic for ties; p-values/confidence can differ across SciPy versions. A clamped heuristic is not a calibrated probability of superiority. MuJoCo, MyoSuite, Pinocchio and OpenSim import this base; Drake imports another, `src/shared/python/perturbation/analyzer_base.py:363`, with matching empty-sample/tie logic but partial-failure provenance and opt-in strict handling at line 436. Native impact confirmed only on MuJoCo. Guard missing data, finite p-values, equality, and strict failure policy first; estimate profile effects from one trial per seed, preserving common random seeds and metric directions in subsequent study design. Existing tests assert only winner membership and confidence range, `tests/unit/perturbation/test_perturbation_base.py:380`, `:392`.
3. **High for measured wrenches — Legacy dashboard loses the free moment in angular impulse.** Public GenericPhysicsRecorder.start / record_step / compute_grf_and_wrench_analysis on two measured contract-fixture samples at t=0,1, F=[0,0,100] N, M_origin=[0,0,7] N·m, CoP at origin. Ground-moment buffer correctly stores 7. Recorder publishes angular_impulse_magnitude=0 N·m·s (expected 7), linear impulse=100 N·s. `src/shared/python/dashboard/_recorder_recording.py:179`, `src/shared/python/dashboard/_recorder_analysis.py:136`, `:265`, `src/shared/python/physics/ground_reaction_forces.py:249`, `:402`. Formula applied is only integral of (CoP−ref)×F; a contact free moment, including pure torsion, is lost. Wrench about origin should use M_origin directly, or M_origin−r_ref×F about another point. Do not add another moment-arm term to an already transported moment. Distinguish the legacy method's result from the newer canonical per-foot service. The test uses a six-component provider, supported explicitly by recording lines 183–186, not proof that the default MuJoCo contact query supplies such a wrench.
4. **Medium — Unavailable planes yield measured-looking zero projections.** In the same dashboard check, force magnitude was 100 N and no club trajectory/FSP was available. The returned fsp={} but all six wrench_swing_plane channels were numerical zero arrays. `src/shared/python/dashboard/_recorder_analysis.py:209`, `:253`. Status must flow into each exported plot/series; an unrelated empty FSP object is easy for consuming plotters to miss. CoP and moment buffers also initialize as all zeros at `src/shared/python/dashboard/recorder.py:219` and `:222`. Require unavailable/available-zero behavior separately with valid frame IDs and masks.
5. **Medium, legacy verifier only — Two empty GRF series pass every check.** `src/shared/python/physics/ground_reaction_forces.py:602`, `:613`, `:622` and short-series returns at `:242`. With times=[], F/M/CoP arrays shape (0,3), validate_grf_cross_engine reports force_magnitude=True, cop_position=True, angular_impulse=True. No production callsite found under src/scripts, and no package-wide certification claim follows. Require data-window/sample sufficiency, explicit skipped/unavailable, matching time bases. Distinct from the intended magnitude-only comparison.
6. **OpenSim timing and resource follow-ups.** `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:334`, `:344`, `:361`: records t=step*dt before each integration and does not capture the integrated final sample. With .10 end and .01 step the last returned time is .09 s, whereas motion_duration uses the last minus first timestamps in `src/shared/python/perturbation/perturbation_base.py:393`. Min-two-steps can extend past requested times for shorter intervals. Default constructor at analyzer.py:269 constructs CWD/minimal_pendulum.osim; it reuses an arbitrary existing file of that name, or creates a persistent file. Unit fixture at `tests/unit/engines/opensim/test_opensim_perturbation_analyzer.py:208` instantiates default with no model path. Separate file-isolation work and a native terminal-state check from correcting runtime fallbacks. No live OpenSim SDK for this check.

### Dossier and Roadmap Adjustments

- **Catalog.** Keep native asset compile/forward/step, GTK/Qt pixel checks, canonical package loading, and user-facing product routes as separate qualification columns. Raw broken bilateral vs working generated adapter demonstrates why. Main-guard inventories and name-matched tests describe discovery rather than actual product pathways. For #16057 and #16082 identify each adapter, source quantity/provenance, synchronization, frame and pixel qualification independently. Existing FSP/ISP/MacKenzie code does not close all issue acceptance criteria. Original raw MJCF status table lists files as partial despite qualifying some below; connect rows to their own receipt.
- **Scientific dossier.** Lead with a user-observable route and counterexample. Keep the regex index searchable but clearly subordinate to rerunnable results. The shared comparison failure, MuJoCo endpoint/FK inconsistency and recorder angular impulse are scientifically consequential. Distinguish conditional fallback corruption from uncaught exceptions on missing bindings, and legacy from canonical. F01/F02 are one root cause with two physical counterexamples. Preserve no-claim boundaries for real-patient/athlete/clinical correctness and unavailable SDKs.
- **Architecture.** Reconcile the two perturbation base implementations (strictness/failure ledger, report types, fake sample logic) before extracting large unrelated classes: divergences currently alter statistical decisions depending on engine. Trace the public Unreal import via `src/unreal_integration/__init__.py:122` vs old factory via `src/unreal_integration/_viewer_factory.py:4`. Before a new Tools bootstrap initiative, inspect working remediation already at `src/__init__.py:143`–148 and installed-provider support at `:112`. A raw successful hash match or zero obvious imports does not justify file deletion.
- **CI dossier.** Single successful run 46823039992 is merge_group. Verify wall time vs required-check path; no globally ranked tests from blocked log host. Summed job elapsed divided by N is a historical-load heuristic, not a lower bound on a different partition with xdist idle/skew/setup overlap. No empirical acceleration yet. The independent CI lane reproduced explicit fast-tier file paths assigned to every shard; make exact multiplicity (coverage union alone misses duplicates), directory and explicit-file scopes, changed tier, and empty selection part of acceptance before adding concurrency. Compare equivalent event, selected set, workers, runner supply, cache warmth and queue timings. Report a pilot's range/median and finite-sample p95 uncertainty; five samples are inadequate for a reliable p95 service-level claim.
- **Suggested implementation ordering.** (1) Correct recorder applied generalized torque vs actuator command including non-unit transmission/nu != nv, and restore per-channel observability/physical moments in separate slices. (2) Fix falsely conclusive perturbation comparison and missing strict failure semantics; do not weight empty data as zeros. (3) Synchronize native MuJoCo perturbation FK with each recorded generalized state. (4) Fix fast-tier test multiplicity and ship repeatable per-tier selection/duration receipts under #16139. (5) Guard OpenSim perturbation fallback/actuator/EE contract with a qualified native positive response, named end effector and failure fixtures. (6) Close raw contact availability and dimensional GRF gap in bounded legacy/HTTP/recorder slices. (7) Prioritize metadata-loss on terrain/public interchange and active high-ROI user request issues against large refactors. (8) Repartition empirically once receipts and runner capacity justify it. Remaining renderer qualification, feed provenance and frame correctness can be done without touching held hand/Sidekick work. Drop original hand-fix urgency and new generic bootstrap rank. Roadmap effort sizes, user impact frequency and p95 targets remain proposals. Independent recorder-control/terrain/fast-shard evidence came from other audit lanes; directory paths and acceptance receipts should accompany those claims in the final dossier.
- **Safety/ownership of conclusions.** Open #15014 is a cue to check each alleged defect at the pinned SHA; its open state is not a reproduction of all subclaims. Historical #15008 explicitly excludes terrain. Headline release blocking merits runtime/consumer evidence, uncertainty, and failed cases, rather than regex-count volume.

### Reproducibility

Run shell from `/workspace/UpstreamDrift` with the restored Tools pin. Test/probe outputs below live in /tmp. Native or imported-method tests are labeled separately above. The deliberately failed trial path changes one instance's simulation callable and preserves its real nominal simulation, avoiding a false claim of routinely failing native dynamics.

```sh
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/astracache QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl SDL_VIDEODRIVER=dummy XDG_CACHE_HOME=/tmp/astracache PYTHONPATH=.:vendor/ud-tools/src
/workspace/venvs/upstream/bin/python /tmp/upstream-astra-probe.py
/workspace/venvs/upstream/bin/python -c 'import mujoco; from src.engines.physics_engines.mujoco.python.grip_lab_adapter import build_grip_lab_mjcf; m=mujoco.MjModel.from_xml_string(build_grip_lab_mjcf("mujoco_shadow_hand_lab")); d=mujoco.MjData(m); mujoco.mj_forward(m,d); mujoco.mj_step(m,d); print(m.nq,m.nv,m.nu,d.time)'
/workspace/venvs/upstream/bin/python -m pytest -q --no-cov -p no:cacheprovider tests/unit/test_ground_reaction_forces.py tests/unit/physics/test_cop_consolidation.py tests/unit/perturbation/test_perturbation_base.py tests/unit/engines/opensim/test_opensim_perturbation_analyzer.py --junitxml=/tmp/upstream-astra-review-tests.xml
```

All three commands exited 0. XML has 95 selected tests, 0 errors, 0 failures and 0 skips (4.929 s). Repository default marker expression filters native/slow tests; this test count is not native OpenSim evidence. Runtime was CPython 3.12.14, MuJoCo 3.17.0, SciPy 1.18.1 and NumPy 2.5.5. Standalone SciPy returned p=NaN on constant vs constant and p=1 for [1,2,3] vs itself. All probe source is preserved below for replay in another checkout.

```python
from types import SimpleNamespace as NS
import numpy as np, mujoco
from src.shared.python.physics.ground_reaction_forces import extract_grf_from_contacts, GRFTimeSeries, validate_grf_cross_engine
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import MuJoCoPhysicsEngine
from src.engines.physics_engines.mujoco.python.perturbation.analyzer import MuJoCoPerturbationAnalyzer
from src.shared.python.perturbation.config import PerturbationConfig
from src.engines.physics_engines.opensim.python.perturbation.analyzer import OpenSimPerturbationAnalyzer
from src.shared.python.dashboard.recorder import GenericPhysicsRecorder

e=MuJoCoPhysicsEngine()
e.load_from_path('src/engines/physics_engines/mujoco/models/simple_pendulum.xml')
e.forward()
r=extract_grf_from_contacts(e,['pendulum'])
print('native legacy GRF',mujoco.__version__,e.data.ncon,e.compute_gravity_forces(),e.compute_contact_forces(),r.force,r.estimated)

xml='<mujoco><option timestep="0.1" gravity="0 0 0" integrator="Euler"/><worldbody><body name="slider"><joint name="x" type="slide" axis="1 0 0"/><geom type="sphere" size=".1" mass="1"/></body></worldbody><actuator><motor joint="x"/></actuator></mujoco>'
a=MuJoCoPerturbationAnalyzer(model_xml=xml,t_end=.4,ee_body_name='slider')
p={'coeffs':[[1.]]}
a.set_base_torque_profile(p)
r=a._nominal_result
print('native trajectory t,q,v,EE_x,KE',np.column_stack((r.t,r.qpos_traj[:,0],r.qvel_traj[:,0],r.ee_pos_traj[:,0],r.kinetic_energy_traj)))
ref=mujoco.MjData(a._model)
ref.qpos[:]=r.qpos_traj[-1]; ref.qvel[:]=r.qvel_traj[-1]; mujoco.mj_forward(a._model,ref)
print('forward FK, KE at recorded endpoint',ref.xpos[-1],ref.energy[1])
cfg=PerturbationConfig(n_trials=2,noise_amplitude=0,seed=2026,min_success_rate=1.,raise_on_partial_results=True)
c=a.compare_profiles(p,p,cfg)
print('identical native profiles',c.winner,c.confidence,{k:v['winner'] for k,v in c.metric_comparisons.items()})
cfg.noise_amplitude=.1
native=a._simulate
def fail_if_perturbed(coeffs):
    if coeffs!=p['coeffs']:raise RuntimeError('Injected integration failure')
    return native(coeffs)
a._simulate=fail_if_perturbed
c=a.compare_profiles(p,p,cfg)
s=a.run_batch(cfg)
print('all nonnominal runs deliberately failed; strict config',c.winner,c.confidence,c.metric_comparisons,'batch',s.success_rate,s.failures)

class Body:
    def __init__(self,pos): self.pos=pos
    def findStationLocationInGround(self,state,loc):return self.pos
class Bodies:
    def __init__(self):self.bodies=[Body([1.,2.,3.]),Body([7.,8.,9.])]
    def getSize(self):return 2
    def get(self,index):return self.bodies[index]
os=object.__new__(OpenSimPerturbationAnalyzer); os._ee_body_name='requested_first'
print('OpenSim adapter requested first but obtains',os._end_effector_position(NS(Vec3=lambda *a:a),None,Bodies(),NS(findStationLocationInGround=lambda s,pos:pos), np.zeros(2)))

class Engine:
    t=0.
    def get_full_state(self): return {'q':np.array([0.]),'v':np.array([0.]),'t':self.t,'M':np.array([[1.]])}
    def compute_contact_forces(self): return np.array([0.,0.,100.,0.,0.,7.])
eng=Engine(); rec=GenericPhysicsRecorder(eng,max_samples=4,initial_capacity=4);rec.start()
rec.record_step();eng.t=1.;rec.record_step()
r=rec.compute_grf_and_wrench_analysis(impact_time=.5)
print('dashboard measured force and moment',rec.data['ground_forces'][:2],rec.data['ground_moments'][:2], 'measured wrench -> summary',r['grf_analysis'],'FSP missing',r['fsp'],{k:v.tolist() for k,v in r['wrench_swing_plane'].items()})
empty=GRFTimeSeries(np.empty(0),*(np.empty((0,3)) for _ in range(3)))
print('cross validation, no samples',validate_grf_cross_engine(empty,empty))
 ```

### Airborne Control for F02

A second native run used a genuinely free-falling 2 kg rigid sphere named foot, center initially 2 m above a floor, radius .1 m, gravity 9.80665 m/s². After five default .002 s steps, t=.01, z=1.999411601, vz=−.0980665, ncon=0, native force=[0,0,0] N, legacy output=[0,0,19.6133] N, estimated=True. Exit 0. This isolates zero-versus-unavailable even when generalized gravity is a dimensionally legitimate pure translation. The independent single-hinge fixture above isolates the rotational N·m vs N error.

```python
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import MuJoCoPhysicsEngine
from src.shared.python.physics.ground_reaction_forces import extract_grf_from_contacts
e = MuJoCoPhysicsEngine()
e.load_from_string('<mujoco><option gravity="0 0 -9.80665"/><worldbody><geom type="plane" size="5 5 .1"/><body name="foot" pos="0 0 2"><freejoint/><geom type="sphere" size=".1" mass="2"/></body></worldbody></mujoco>', 'xml')
e.forward()
for _ in range(5):
    e.step()
f = extract_grf_from_contacts(e, ['foot'])
print(e.get_time(), e.data.ncon, e.data.qpos[2], e.data.qvel[2], e.compute_contact_forces(), f.force, f.estimated)
```


## Historical Model/Data Audit Reconciliation

Audited production source SHA: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. Read-only second-wave review, source unchanged. Current open issue #15014 is a historical checklist, not proof all eleven findings still occur. Its body cites November 10 source (`02450ff99d`/`c8814a1b9d`), while the current source contains explicit fixes and regressions.

### Issue #15014 Reconciliation Table

| Historical Item | Current Source and Evidence | Current Disposition |
|---|---|---|
| C1 Simscape world right/left prose | `src/motion_capture/reconstruct/model/golfer.py:27` says y golfer-left, and exported convention note `:320` agrees; matrix `:53` remains proper right-handed re-axing. | Fixed at inspected SHA. Do not repeat the historical misleading-header claim. |
| C2 inverse pelvis translation map | `src/motion_capture/reconstruct/model/golfer.py:350`–355 stacks Simscape translation and multiplies by inverse orthogonal map. Actual regression `tests/motion_capture/reconstruct/model/test_golfer.py:171` tests inversion; original hand overwrite is no longer required. | Fixed on inspected path; selected regression suite passed. This is Python frame transformation evidence, not MATLAB R2025b execution. |
| C3 Dempster/Zatsiorsky mass over-normalization | `src/shared/python/anthropometrics/estimators/_ratio_table_estimate.py:77` calls `resolve_humanoid_segment_table`, implemented by `src/shared/python/anthropometrics/estimators/_humanoid_expansion.py:1`/`:128`, carving virtual masses and splitting trunk rather than repeating full trunk mass. `tests/unit/anthropometrics/test_coarse_table_mass_fractions_15014.py:68` asserts published limb fractions. | Fixed headline numerical error. Actual estimates at 73kg: Dempster left thigh7.3kg, Zatsiorsky10.3368kg; both total73kg. These estimates are population-prior models, not subject calibration. |
| C4 rotations dropped in converter | URDF joint/visual RPY now goes through `_rpy_to_mjcf_quat_attr` (`src/shared/python/model_generation/converters/mjcf_converter.py:145`, `:445`, `:489`), and regression test has nonzero joint/visual rotations (`tests/unit/tools/model_generation/test_mjcf_converter_roundtrip.py:167`). But inertial orientation still dropped and MJCF Euler semantics still wrong (M01/M02 below). | **Partially fixed, two reproduced remaining defects.** Do not describe converter as dropping every joint rotation now. |
| C5 model geometry lengths versus de Leva endpoint lengths | `docs/user_guide/anthropometrics.md:67` distinguishes estimator conventions; test `tests/unit/anthropometrics/test_mocap_review_15014c.py:61` requires model-geometry/endpoint disclosure. | Disclosure/test added. No independent anatomy/inertia calibration performed here; disclosure is not proof physical estimates satisfy a specific subject's inertias. |
| C6 fabricated circular C3D markers | `src/shared/python/data_io/export.py:445` now explicitly refuses this joint-angle placeholder, logs canonical marker exporter and returnsFalse at`:463`, with no file written. Real marker path points to `src.motion_capture.canonical_c3d_exporter.export_markers_to_c3d`. | Hazard fixed fail-closed. This compatibility hook is intentionally unsupported, not a working C3D writer. Distinguish canonical real marker exporter from dataset UI formats (W3). |
| C7 anatomical joint-axis interpretation | Elbows retain y-axis at `src/shared/python/humanoid_character_builder/core/segment_definitions.py:591`/`:600`. Original finding was medium-confidence global-frame derivation. | Unresolved anatomical qualification, not newly proved defect: needs frame-chain/FK derivation on actual generated model and anatomical reference. No scalar axis-text inference promoted to native bug. |
| C8 Drake free-base naming/convention | `tests/unit/anthropometrics/test_mocap_review_15014c.py:77` checks explicit distinction between synthetic XYZ revolute chain, Drake RollPitchYaw and quaternion native layout; corresponding adapter/guide documentation updated. | Documentation correction verified by selected tests; native Drake interoperability unverified in container. |
| C9 lumbar axis/range interpretation | Historical low/medium-confidence concern depends on local body frames and physical specification. | Not native-requalified; no new finding asserted. Preserve question in issue until independent actual FK/joint-coordinate interpretation. |
| C10 gait-origin 6Hz filter default | `tests/unit/anthropometrics/test_mocap_review_15014c.py:87` checks explicit gait-origin/downswing warning and 12–20Hz guidance in filter docstring. | Disclosure fixed; data-specific cutoff adequacy unverified. Do not treat a doc warning as a validated filtering protocol. |
| C11 sibling Tools module shadowing | `src/shared/python/anthropometrics/estimators/_local_anthropometry.py:13` fails closed when resolved anthropometry file escapes local shared-Python root. Regression test `tests/unit/anthropometrics/test_mocap_review_15014c.py:20` checks external/missing provenance rejection. Actual runtime module locations confirmed local. | Guard implemented and tests pass. Broader arbitrary path contamination is not globally proved impossible. |

### M01 [HIGH] — Rotated Inertial Frames Still Lose Their Physical Tensor Orientation

Exact paths: `src/shared/python/model_generation/converters/urdf_parser.py:548` reads inertial `<origin xyz>` but ignores `rpy`; `:565` stores tensor components directly as if in link frame. MJCF emitter `src/shared/python/model_generation/converters/mjcf_converter.py:153` writes inertia unchanged with no orientation at`:172`. Reverse MJCF parser `:582` reads `diaginertia/fullinertia` without the inertial quaternion/Euler rotation, and exported URDF origin becomes zero rotation.

Concrete source-level numeric reproduction (no SDK mock): a valid anisotropic inertia `diag(0.1,0.2,0.25)` kg·m² with URDF inertial `rpy=(0,0,π/2)` should be `diag(0.2,0.1,0.25)` in the link frame. Actual parser returns `(0.1,0.2,0.25)` and emitted MJCF has `diaginertia="0.1 0.2 0.25"` with no `quat`, changing physical inertia. Reverse input with MJCF inertial quaternion `[sqrt(.5),0,0,sqrt(.5)]` likewise becomes URDF `rpy="0 0 0"` with unchanged diagonal.

Impact: imported and converted non-axis-aligned inertial frames change angular momentum/dynamics even though newer joint/visual rotation tests pass. Minimal repair: preserve inertial orientation explicitly or rotate the full symmetric inertia tensor into the declared canonical link basis (`R I Rᵀ`), retaining COM translation and sign/order. Acceptance requires nonzero inertial orientation + anisotropy + offdiagonal tensor cases in both directions, followed by native mass-matrix/energy equivalence. Do not merely add `rpy` strings without checking tensor representation and basis.

Probe `/tmp/upstream-model-data-probe.py`, cwd repository root:

```sh
PYTHONPATH=.:vendor/ud-tools/src QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python /tmp/upstream-model-data-probe.py
```

Exit0. Output includes `URDF_PARSE_INERTIA 0.1 0.2 0.25`, `EXPECTED_LINK_FRAME_INERTIA [0.2 0.1 0.25]`, and emitted MJCF/URDF proving rotation loss. Script uses actual `MJCFConverter`, no AST extraction or patched classes. The module's actual runtime file is this local checked-out source, not a different installed Tools version.

### M02 [HIGH] — MJCF Euler Parsing Confuses Intrinsic and Extrinsic XYZ

Exact path: `src/shared/python/model_generation/converters/mjcf_converter.py:205`–209 reads incoming MJCF `euler`, then calls SciPy `Rotation.from_euler("xyz", ...)` (extrinsic lowercase sequence). Default MuJoCo `eulerseq="xyz"` means intrinsic body-axis rotations. Noncommuting multi-axis angles therefore require different URDF fixed-axis RPY; scalar or single-axis cases conceal the issue. Compiler angle unit is processed, but Euler sequence semantics are not propagated into `_origin_from_mjcf_element`.

Actual native MuJoCo3.17 comparison, no mocks: body `euler=".3 .4 .5"`, compiler `angle="radian"`, native body quaternion `[0.93159059,0.19050591,0.15409708,0.26851547]`. Converter reports fixed-axis URDF RPY `(0.3,0.4,0.5)`. Rotation difference is **0.2702068655365762rad (~15.48°)**.

Exact command, exit0:

```sh
PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/upstream/bin/python - <<'PY'
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
import defusedxml.ElementTree as ET
from src.shared.python.model_generation.converters.mjcf_converter import _origin_from_mjcf_element
xml='<mujoco><compiler angle="radian"/><worldbody><body name="b" euler=".3 .4 .5"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
m=mujoco.MjModel.from_xml_string(xml)
w,x,y,z=m.body_quat[1]
native=Rotation.from_quat([x,y,z,w]).as_matrix()
o=_origin_from_mjcf_element(ET.fromstring(xml).find('.//body'),'radian')
converted=Rotation.from_euler('xyz',o.rpy).as_matrix()
print(m.body_quat[1],o.rpy,Rotation.from_matrix(native.T@converted).magnitude())
PY
```

Minimal fix: thread validated compiler `angle` **and** `eulerseq` through all body/geom/inertial orientation parsing and convert native rotation to URDF extrinsic RPY/quaternion consistently; fail explicit for unsupported orientation encodings. Acceptance: native body/visual orientation agreement with noncommuting triples, degree/radian units, explicit mixed-case Euler sequences, near-singular representations and quaternion roundtrips. Existing joint quaternion output fix is correct and should be preserved.

### Existing Regressions Executed

From repository root, command:

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/anthropometrics/test_coarse_table_mass_fractions_15014.py tests/unit/anthropometrics/test_mocap_review_15014c.py tests/unit/tools/model_generation/test_mjcf_converter_roundtrip.py tests/unit/data_io/test_export.py tests/motion_capture/reconstruct/model/test_golfer.py --no-cov --junitxml=/tmp/upstream-model-data-tests.xml
```

Exit0: **77 passed, 1 deselected**, 4 warnings in12.56s. Native Drake/OpenSim/Simscape were not run. Passing tests establish implemented fixes on covered cases but do not cover M01/M02. One deselection is default marker filtering, not an executed test.

### Plan Assessment and Ownership

#15014 remains open, but acceptance checkboxes are stale/coarse. Split status into already fixed regressions, disclosed scientific assumptions, remaining concrete converter defects and genuinely unverified anatomical/native items. Do not create an eleven-item duplicate implementation campaign from the historical issue body. The older audit #15008 explicitly excluded terrain; current terrain roundtrip defects therefore add uncovered scope rather than contradicting that audit's claimed execution.

Several converter modules retain child-copy/canonical Tools ownership warnings. This review inspected actual local consumer resolution, not an assertion that all model-generation code belongs locally. Before a code fix choose canonical owner plus pinned consumer update and test both; do not edit vendored source or silently repair only an inactive duplicate. No source or issue changes are authorized by this report.


## Ball, Impact, Putting, and Bunker Provider Review

Audited production source SHA: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. Read-only source/issue inspection and bounded executable probes; no repository files, git state, or GitHub state changed. This second-wave slice covers actual provider selection and a concrete migrated putting adapter inconsistency, not exhaustive ball-flight calibration or full bunker native qualification.

### B01 [HIGH] — Active Putting Adapter's Scientific Queries Disagree With Its Own Corrected Solver

The default putting loader returns `SharedPuttingEngine` (`src/engines/loaders.py:475`, `:484`, `:489`), not the legacy hand-rolled simulator. That matters: finding obsolete code in the old simulator alone would not prove a current route defect. Here the default engine itself contains the discrepancy.

#### B01a: Rolling Slope Acceleration Diverges at the Adapter Boundary

- Canonical putting ground-mode solver explicitly applies solid-sphere rotational inertia: rolling branch scales gravity-on-slope by `5/7` (`src/shared/python/putting_dynamics/solver.py:195`, `:200`–204).
- Active adapter `_slope_accel` still returns full `-g*gradient` (`src/engines/physics_engines/putting_green/python/shared_engine.py:313`–316); `_rolling_drift_accel` uses this unchanged (`:322`), as do `compute_drift_acceleration` (`:216`) and `compute_ztcf` (`:236`). Its module description explicitly says these queries assume steady rolling (:15–20), so the missing rotational correction is not an intentional sliding-model selection.
- Concrete direct-function probe: identical 2% plane, same friction parameters and `(q,v)=(0,0,1,0)`, core `_derivative(..., sliding=False)` = `[-0.4092652362204725, 0] m/s²`; adapter drift = `[-0.3532272362204725, 0] m/s²`. Difference `+0.056038` is `(2/7)*g*0.02`. Sampling a corrected precomputed trajectory can therefore coexist with incorrect generic drift/ZTCF/gravity diagnostics.
- Surgical direction: derive adapter rolling queries from the shared rolling equation/provider rather than maintaining a second slope law. Define whether force-space mass is translational `m` or an effective rolling inertia, and consistently map the rolling constraint; do not indiscriminately multiply every gravity force by 5/7 without defining physical support forces.
- Acceptance: rolling-mode finite-difference acceleration from actual sampled trajectory matches query at same state/phase and surface, for multiple grades/aspects and friction fields. Keep slide/airborne branches explicitly unsupported or separately qualified; `(q,v)` alone does not carry those state channels.

#### B01b: Bias and Inverse-Dynamics Queries Violate the Generic Engine Equation

- Base scientific interface declares bias `C(q,v)+g(q)` (`src/shared/python/engine_core/_dynamics_interface.py:40`) and inverse dynamics `tau=M@qacc+C@v+g` (`:88`); its drift equation is `M^-1*(-C@v-g)` (`:152`).
- `SharedPuttingEngine.compute_bias_forces` instead returns **positive** `mass*drift` (`src/engines/physics_engines/putting_green/python/shared_engine.py:182`–184), and `compute_inverse_dynamics` returns only `mass*qacc` (`:202`–206), with no cancellation of friction/slope bias.
- Same executable state yields `M@drift + bias=[-0.0324474539192126,0] N`, not zero passive control. `compute_inverse_dynamics(compute_drift_acceleration())` returns `[-0.0162237269596063,0] N`, despite this being the adapter's own passive zero-control acceleration. This is a direct algebraic contract failure, separate from the 5/7 slope mismatch.
- Impact: generic cross-engine dynamics/reconstruction and force attribution can be internally inconsistent although the engine passes structural `PhysicsEngine` checks and its sampled putt eventually stops.
- Surgical direction: choose one shared sign convention `M qdd + b = tau`, implement `b=-M*drift` under the declared reduced rolling model, and include bias in inverse dynamics. Define contact/rolling-constraint reaction handling rather than double-counting it.
- Acceptance: native/pure rolling state with zero command satisfies `M@drift+b≈0`; inverse-dynamics of passive drift is zero; arbitrary `qacc` reconstructs through the declared forward equation. Include grade/friction and v=0/restart boundary fixtures.

#### Exact Reproduction

Working directory `/workspace/UpstreamDrift`:

```sh
PYTHONPATH=.:vendor/ud-tools/src QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python /tmp/upstream-putting-core-repro.py
```

Exit **0**; no SDK mocks, no native extension required. Script source:

```python
import numpy as np
from src.engines.physics_engines.putting_green.python.shared_engine import SharedPuttingEngine
from src.shared.python.putting_dynamics import HeightField, SurfaceSpec
from src.shared.python.putting_dynamics.solver import _derivative
s0 = SurfaceSpec.flat_uniform()
s = SurfaceSpec(height=HeightField.planar(2., 0.), friction_field=s0.friction_field, friction=s0.friction)
e = SharedPuttingEngine(s)
e.set_state(np.array([0., 0.]), np.array([1., 0.]))
core = np.array(_derivative((0., 0., 1., 0., 1.), False, s)[2:4])
print('solver_rolling_drift', core.tolist(), 'wrapper_rolling_drift', e.compute_drift_acceleration().tolist())
print('difference', (e.compute_drift_acceleration()-core).tolist())
print('M_drift_plus_bias', (e.compute_mass_matrix()@e.compute_drift_acceleration()+e.compute_bias_forces()).tolist())
print('inverse_for_actual_passive_drift', e.compute_inverse_dynamics(e.compute_drift_acceleration()).tolist())
np.testing.assert_allclose(e.compute_drift_acceleration()[0]-core[0], (2./7.)*9.80665*.02, atol=1e-10)
```

The assertion confirms the faulty current mismatch; it is not the desired regression criterion. Logs preserved `/tmp/upstream-putting-core-repro.log`.

### What Actually Works, Is Deprecated, or Is Unavailable

| Product Path | Actual Invoked Provider / Evidence | Current Verified Status and Important Boundary |
|---|---|---|
| REST `/tools/ball-flight` | `src/api/routes/ball_flight.py:218` → `FlightModelRegistry.get_model` → `.simulate` at :222–227; SciPy RK45 at `src/shared/python/physics/flight_models.py:529`/560 | Real default simulation completed without Rust: 600 samples, carry 230.34084011718522 m, apex 26.17228458150642 m, flight 5.980542403748181 s, termination landed. This is executable provider evidence, not empirical calibration. |
| Matched-swing flight / ball-flight GUI | `src/shared/python/physics/swing_ball_flight_pipeline.py:530` → `BallFlightSimulator`; GUI `src/tools/ball_flight_gui/gui.py:405`–408 | Core simulator gates Rust availability/revision at `src/shared/python/physics/ball_simulator.py:160`–168; actual trajectory call failed closed in this container with missing kernel. **Unverified native flight in container**, not a fabricated Python fallback. |
| Flight coefficient/model families | `src/shared/python/physics/flight_models.py:43`–48, `:80`–95 | REST models intentionally use constant-spin calibration/lift cap distinct from decaying-spin core. Comparing carries across APIs without model identity is not a parity test. Current comments explicitly document the distinction; do not call it hidden approximation solely from different constants. |
| Legacy ball-flight module | `src/shared/python/physics/ball_flight_physics.py:15`–23, :49–77 | Compatibility façade reexports canonical simulator and DTOs; not an independent obsolete integrator to delete. Retirement should preserve external imports. |
| Swept matched-swing impact | `src/shared/python/impact/__init__.py:57` → sweep → resolve → independent ledger → gated launch; `src/shared/python/impact/impulse_balance.py:243`, `src/shared/python/impact/ball_launch.py:62` | Pure numerical impulse tests pass, including oblique spin, friction cone and tampered-state balance rejection. A single-impulse model is an explicit model assumption, not empirical club/ball validation. |
| Bunker F0 launch model | `src/bunkershot3d/ball/pipeline.py:117` → `compute_ball_launch_from_splash` | Explicitly only SPLASH regime; direct/bladed/no-hit/buried-no-release are refused at :138. The transferred impulse remains uncalibrated-model output with provenance, not physically validated bunker prediction. |
| Bunker flight and rollout display | `src/tools/bunker_shot_gui/model.py:552` → `flight.bunker_flight`; `src/tools/bunker_shot_gui/flight.py:70`, :106–114 | Real source path integrates core flight then interpolates first contact and uses green solver; runtime unavailable here because Rust kernel absent. Earlier issue prose stating no rollout anywhere is historical and should not be repeated as current truth. |
| Bunker “3D sand” | `src/bunkershot3d/solvers/capability.py:1`–24 | Honest fail-closed register: F0 DRFT has no transported sand; F1 MPM is **2D plane strain**, continuum points with cylindrical ball; extruding a 2D slice is not genuine resolved 3D grain physics. Chrono path is coarse-grained mock-tested debt. Displayed particles do not prove 3D spherical spin or native grain trajectories. |
| Putting default | `src/engines/loaders.py:475`, `src/engines/physics_engines/putting_green/python/shared_engine.py:10`–20 | Shared full airborne/slide/roll mode machine precomputed and sampled. Counterfactual reduced-model queries remain inconsistent (B01). The earlier source solver's 5/7 fix exists; do not claim all putting integration still applies full g. |
| Offline Putting Studio JS | `src/apps/putting_studio/SUNSET.md:1`, :29–35 | Intentionally retained offline copy with size/no-network/parity gates, not arbitrary dead duplication. Source says fixtures detect drift, not physical accuracy (:49 onward). Do not delete without meeting sunset criterion. |

### Readiness and Plan Reconciliation

Current open issue bodies are from parent-provided `/tmp/upstream-open-issues.json`; source statements are verified at audited SHA, whereas issue prose may describe older commits.

- **#15008 / closed child #15010:** parent audit lists slope factor, flight-model disagreement and angular-impulse defects as addressed. Current rolling solver visibly includes 5/7, and current impulse model has explicit torque/energy ledger tests. B01 is a residual **active adapter migration** defect, not justification to repeat the whole old issue as unresolved. Add a shared-engine query/trajectory conformance test, rather than only testing old green-surface slope parity.
- **#15443 (matched-golfer end-to-end flight):** the investigation-first sequencing is sound: distinguish delivery spin/loft/timing versus flight model, per-club reference fixtures, then fixes. It already records why rigid-shaft delivery changes spin loft and why stale Rust physics revisions matter. Preserve provider identity, published launch-condition source/uncertainty, spin-decay/model-family distinctions and held-out reference shots. A benchmark of the REST constant-spin provider cannot qualify the Rust matched-swing route. Do not tune lift/drag merely to hit one desired carry number. Full sourced reference-flight campaign not executed here due missing kernel.
- **#15805 (Bunker realism):** freeze baseline → frame/orientation → signed impulse handoff → shared timestamped playback → calibration is well ordered. Keep F0 `beyond_validation` visible and prohibit fake particles; F1 plane-strain limitation remains even when real 2D MPM snapshots are rendered. Add an explicit capability acceptance that rejects claims of genuine 3D grain motion or spherical 3D ball spin until a qualifying backend exists. The 8–15 m desired carry target and 4,000–8,000 rpm expectation are not independent measurements by themselves; require sourced reference conditions and calibration/held-out split.
- **Bunker qualification:** `src/bunkershot3d/vandv/measurement_intake.py:193` derives shipped credibility from admitted measurement records and rejects synthetic records (:213). Docstring says register is empty today (:203); actual measurement inventory was not modified or independently empirically acquired here. A passing solver/render test is not a claim of calibrated bunker realism.
- **#14141 putting migration:** loader is already on the shared adapter, so deletion of legacy simulator files must wait for consumer/parity closure. Generic engine contract tests need actual dynamical identities, not just Protocol isinstance or speed-at-rest tests (`tests/unit/engines/putting_green/test_shared_engine.py:40`, :78).

### Executed Validation Ledger

All commands used repository working directory, only /tmp outputs, no test/source mutations.

1. Direct putting mismatch probe above: exit **0**, observed B01a/B01b values recorded.
2. `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/impact tests/bunkershot3d/solvers/test_capability_9688.py tests/bunkershot3d/ball/test_contact_regimes_9544.py tests/bunkershot3d/ball/test_pipeline_handoff.py tests/unit/putting_dynamics/test_engine_parity.py --no-cov --junitxml=/tmp/upstream-ball-bunker-tests.xml`: exit **0**, **114 passed, 1 skipped**, 3 warnings, 3.51s. Skip is strict Rust flight handoff; cannot count it as passed. Tested physics/capability contracts, not native full F1/DEM solve.
3. Actual provider script via `PYTHONPATH=.:vendor/ud-tools/src MPLCONFIGDIR=/tmp/bb-mpl /workspace/venvs/upstream/bin/python - <<'PY'`: called `_simulate_one(FlightModelType.WATERLOO_PENNER, BallFlightSimulationRequest())`, obtained numeric landed result; then called `BallFlightSimulator().simulate_trajectory(...)`, caught expected `RuntimeError` reporting missing strict kernel. Exit **0**. This is an actual provider function execution, not an HTTP/server/browser test.
4. Additional shared-engine, ball-flight API and tangential-impact suite recorded separately below after completion.

No speed/performance/empirical accuracy claim is made. OpenSim, DEM native sand, Rust ball flight and full end-to-end matched-golfer launch remain unverified in this container.

Additional suite complete: `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MPLCONFIGDIR=/tmp/upstream-bb-mpl XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/engines/putting_green/test_shared_engine.py tests/api/test_routes_ball_flight.py tests/unit/physics/test_impact_tangential_impulse.py --no-cov --junitxml=/tmp/upstream-ball-provider-tests.xml` exited **0**: **62 passed**, 6 warnings in 7.03s. This includes actual SciPy flight model endpoint/helper tests and shared-adapter structural/state tests; its passing result does not refute the newly reproduced query-identity gaps. Output `/tmp/upstream-ball-provider-tests.log`. Repository `git status --short` was empty at end of this review (parent owns documentation commits).


### Model Interchange Reproduction Source

```python
import numpy as np
from scipy.spatial.transform import Rotation
import defusedxml.ElementTree as ET
from src.shared.python.model_generation.converters.mjcf_converter import MJCFConverter
from src.shared.python.anthropometrics.estimators.from_dempster import DempsterEstimator
from src.shared.python.anthropometrics.estimators.from_zatsiorsky import ZatsiorskyEstimator
conv=MJCFConverter()
for cls in [DempsterEstimator,ZatsiorskyEstimator]:
 s=cls().estimate(subject_id='audit',height_m=1.741,mass_kg=73.,sex='M')
 seg=dict(s.segments);print(cls.__name__,'thigh_kg',seg['left_thigh'].mass_kg,'total_kg',sum(p.mass_kg for _,p in s.segments))
xml='''<robot name="rotated_inertia"><link name="base"><inertial><origin xyz="0 0 0" rpy="0 0 1.5707963267948966"/><mass value="1"/><inertia ixx="0.1" iyy="0.2" izz="0.25" ixy="0" ixz="0" iyz="0"/></inertial></link></robot>'''
parsed=conv._urdf_parser.parse(xml)
I=parsed.links[0].inertia
print('URDF_PARSE_INERTIA',I.ixx,I.iyy,I.izz)
rot=Rotation.from_euler('xyz',[0,0,np.pi/2]).as_matrix();expected=rot@np.diag([.1,.2,.25])@rot.T
print('EXPECTED_LINK_FRAME_INERTIA',np.diag(expected))
out=conv.urdf_to_mjcf(xml);inertial=ET.fromstring(out).find('.//inertial');print('EMITTED_MJCF_INERTIAL',dict(inertial.attrib))
assert np.allclose([I.ixx,I.iyy,I.izz],[.1,.2,.25]);assert np.allclose(np.diag(expected),[.2,.1,.25])
mjcf='''<mujoco><compiler angle="radian"/><worldbody><body name="base"><inertial mass="1" pos="0 0 0" diaginertia=".1 .2 .25" quat=".7071067811865476 0 0 .7071067811865476"/></body></worldbody></mujoco>'''
u=conv.mjcf_to_urdf(mjcf);elem=ET.fromstring(u).find('.//inertial');print('EMITTED_URDF_INERTIAL',ET.tostring(elem,encoding='unicode'))
print('PROBE_COMPLETE')
```


## Whole-Source Triage Index (Unconfirmed)

All matches below are triage leads, not asserted bugs. Context must distinguish documented optional rendering, intentional approximations, error provenance, seeded outer callers, and native scientific substitutes. This index preserves scope beyond the manually verified findings.

### Fallback / Heuristic / Approximation — 1446 Matches

| Source | Matched Source Text |
|---|---|
| `scripts/_urdf_campaign_issues_parts/testing.py:249` | `"[tests] Mesh inertia tests blocked by torch DLL — torch-free fallback",` |
| `scripts/_urdf_campaign_issues_parts/testing.py:267` | `2. Add a torch-free fallback for the unit test (mock the torch tensor` |
| `scripts/assess_repository.py:161` | `# Heuristic: check for performance profiling tools or imports` |
| `scripts/assess_repository.py:184` | `# use fake placeholder values; everything else (src, scripts, tooling) is` |
| `scripts/automerge_guard.py:593` | `Used after the REST fallback, whose route may not honour the requested` |
| `scripts/automerge_guard.py:800` | `exactly one fallback ''PUT repos/{repo}/pulls/{pr}/ccr/auto_merge'' is made,` |
| `scripts/check_declared_route_producers.py:7` | `built that bundle, so a clean checkout served the honest fallback instead of` |
| `scripts/check_declared_route_producers.py:38` | `# API mounts and the build command the route's fallback page documents:` |
| `scripts/check_declared_route_producers.py:41` | `# - base-path authority (UpstreamDrift): the /tools/impact-explorer fallback` |
| `scripts/check_document_title_case.py:18` | `from xml.etree import ElementTree  # type: ignore[no-redef]  # nosec B405  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - fallback only when defusedxml is absent` |
| `scripts/check_no_print_calls.py:139` | `# Fallback keeps local/dev usage working when origin/main is unavailable.` |
| `scripts/check_pytest_intree_testpaths.py:12` | `else:  # pragma: no cover - Python 3.10 fallback` |
| `scripts/check_version_consistency.py:17` | `except ImportError:  # pragma: no cover - Python 3.10 fallback` |
| `scripts/ci/check_config_secret_separation.py:63` | `"""Verify .env.example contains only non-sensitive placeholder credentials."""` |
| `scripts/ci/check_config_secret_separation.py:81` | `f".env.example contains suspicious non-placeholder value for secret key '{key}'"` |
| `scripts/ci/check_deleted_test_files.py:265` | `"--fallback-to-base",` |
| `scripts/ci/check_gui_thread_blocking_ratchet.py:17` | `Heuristic (deliberately coarse -- a file-level signal, not a per-handler` |
| `scripts/ci/check_phantom_guard_paths.py:14` | `''--changed-files'') — the same GitHub API list the count fallback in` |
| `scripts/ci/check_phantom_guard_paths.py:123` | `result and must not trigger the API fallback.` |
| `scripts/ci/check_unrun_suite_exclusions.py:16` | `else:  # pragma: no cover - Python <3.11 fallback` |
| `scripts/ci/check_urdf_layering.py:55` | `# — that's its whole purpose. The static check's heuristic flags it` |
| `scripts/ci/export_pinocchio_force_overlay_evidence.py:367` | `print(f"Playwright screenshot capture fallback: {exc}")` |
| `scripts/ci/export_video_force_overlay_evidence.py:347` | `print(f"Playwright screenshot capture fallback: {exc}")  # noqa: T201` |
| `scripts/ci/run_mypy.py:15` | `# Fallback to manual parsing if on Python < 3.11` |
| `scripts/ci/run_mypy.py:31` | `# Fallback manual parsing` |
| `scripts/ci/shared_buildkit.py:19` | `''action=fallback'' with an empty ''builder'' output, the caller builds with the` |
| `scripts/ci/shared_buildkit.py:21` | `why. ''--strict'' turns the fallback into a failure for canary/diagnostic runs.` |
| `scripts/ci/shared_buildkit.py:53` | `Action = Literal["reused", "created", "upgraded", "recreated", "fallback"]` |
| `scripts/ci/shared_buildkit.py:62` | `''None'' when the caller must use the default builder (''action="fallback"'').` |
| `scripts/ci/shared_buildkit.py:166` | `return EnsureResult(None, "fallback", f"{action} failed: {error}")` |
| `scripts/ci/shared_buildkit.py:170` | `None, "fallback", f"{action} builder unhealthy: {verified.detail}"` |
| `scripts/ci/shared_buildkit.py:194` | `"""Make the shared builder healthy on the pinned image, or report a fallback.` |
| `scripts/ci/shared_buildkit.py:208` | `"fallback",` |
| `scripts/ci/shared_buildkit.py:214` | `return EnsureResult(None, "fallback", f"docker error: {exc}")` |
| `scripts/ci/shared_buildkit.py:237` | `if result.action == "fallback":` |
| `scripts/ci/start_api_server.py:66` | `# Fallback security check` |
| `scripts/ci/verify_impact_explorer_bundle.py:5` | `merely an HTTP 200 or the fallback page — and the provider artifact revision` |
| `scripts/compact_swing_dataset.py:467` | `# Total work approximation: trapezoidal integral of sum_j tau_j * qd_j.` |
| `scripts/companion_catalog.py:245` | `fallback = data.get("name")` |
| `scripts/companion_catalog.py:246` | `if isinstance(fallback, str) and fallback.strip():` |
| `scripts/companion_catalog.py:247` | `data["description"] = fallback.strip()` |
| `scripts/companion_catalog.py:836` | `otherwise emit fallback pending records with explicit reasons.` |
| `scripts/export_player_models.py:182` | `"Tiger Woods 2000 forbids the tour-average/sized-candidate fallback "` |
| `scripts/export_player_models.py:667` | `help="Export the exact hash-pinned Tiger Woods 2000 model (no fallback)",` |
| `scripts/f05b_native_paired_receipt.py:158` | `"fallback call. No process launch or pytest collection charged."` |
| `scripts/f05d_native_manifold_receipt.py:202` | `"setup, every accepted or fallback call, native execution, frozen "` |
| `scripts/generate_club_head_assets.py:8` | `head frame x=target y=up z=toe), so the fallback is byte-identical to the` |
| `scripts/generate_engine_matrix.py:249` | `# Fallback to in-memory ledger scan if file does not exist` |
| `scripts/grip_closure_report.py:50` | `"myosuite", "pinned myo_sim assets unavailable: placeholder scene"` |
| `scripts/migrate_api_keys.py:119` | `# Fallback to simple logic if URL parsing fails` |
| `scripts/post_spec_reminder.py:68` | `- **Fallback:** update 'SPEC.md' directly:` |
| `scripts/pre_push_agent_check.py:6` | `"""Git pre-push fallback: run ''scripts/agent-check'' on the push range."""` |
| `scripts/render_force_overlay_gallery.py:386` | `<div class="placeholder">Skipped in Headless CI</div>` |
| `scripts/render_force_overlay_gallery.py:407` | `.placeholder {{ height: 180px; display: flex; align-items: center; justify-content: center; background: #2a2a2a; border-radius: 4px; color: #888; font-style: italic; }}` |
| `scripts/render_forces_showcase.py:39` | `the strict feed itself — an approximation is never substituted for it. Each` |
| `scripts/render_forces_showcase.py:120` | `Raised instead of substituting an approximation (#16117).` |
| `scripts/render_forces_showcase.py:344` | `f"ZTCF/ZVCF audit ({reason}); no approximation is substituted (#16117)"` |
| `scripts/render_v2_trunk_stills.py:5` | `A viewer that cannot render, or a blank frame, is an error, never a placeholder.` |
| `scripts/research/proximal_distal_energy/bounded_event_multiple_shooting.py:242` | `''memo'' is an exactness-preserving cache, not an approximation: the` |
| `scripts/research/proximal_distal_energy/forward_two_arm.py:6` | `solver residual are recorded; no least-squares or singular fallback exists.` |
| `scripts/research/proximal_distal_energy/forward_two_arm.py:149` | `raise ValueError("constraint projection is singular; no fallback is allowed")` |
| `scripts/research/proximal_distal_energy/moving_base_flexible_club.py:579` | `raise ValueError("KKT system is singular; no fallback is allowed") from exc` |
| `scripts/research/proximal_distal_energy/moving_base_flexible_club.py:663` | `raise ValueError("constraint projection is singular; no fallback is allowed")` |
| `scripts/research/proximal_distal_energy/moving_base_modal_shaft.py:620` | `raise ValueError("KKT system is singular; no fallback is allowed") from error` |
| `scripts/research/proximal_distal_energy/moving_base_modal_shaft.py:702` | `raise ValueError("constraint projection is singular; no fallback is allowed")` |
| `scripts/research/proximal_distal_energy/register_articulated_shaft_claims.py:159` | `"No physical shaft is identified; the first-mode approximation is not adequate by inheritance for high-frequency loading.",` |
| `scripts/research/proximal_distal_energy/register_trajectory_control_authority_claims.py:92` | `"frozen operating-point approximation",` |
| `scripts/research/proximal_distal_energy/run_observer_recovery_study.py:283` | `"The observer is a first-order delayed approximation, not an identified human sensory estimator.",` |
| `scripts/research/proximal_distal_energy/scapulothoracic_contact_screen.py:247` | `fallback: FloatArray / None = None,` |
| `scripts/research/proximal_distal_energy/scapulothoracic_contact_screen.py:273` | `if fallback is None` |
| `scripts/research/proximal_distal_energy/scapulothoracic_contact_screen.py:274` | `else (initial, result.x, np.clip(fallback, lower, upper))` |
| `scripts/research/proximal_distal_energy/scapulothoracic_contact_screen.py:475` | `fallback=embedded,` |
| `scripts/research/proximal_distal_energy/two_arm_closed_loop.py:526` | `raise ValueError("KKT system is singular; no least-squares fallback") from exc` |
| `scripts/research/shot_pattern_analysis/supplement_parent_verifier.py:115` | `"""Use isolated imports and exact runtime checks, never current-source fallback."""` |
| `scripts/run_assessment.py:86` | `"""Return placeholder for unsupported assessment categories."""` |
| `scripts/shared_tools/check_tools_pins.py:15` | `The gitlink wins for the source tree (tests, Docker, launcher fallback); the` |
| `scripts/spec_rows_merge_driver.py:145` | `placeholder = [sc.Row(date="0000-00-00", key="#0", summary="ROWS-PLACEHOLDER")]` |
| `scripts/spec_rows_merge_driver.py:146` | `stub_base = sc.replace_rows(base_text, base_log, placeholder)` |
| `scripts/spec_rows_merge_driver.py:147` | `stub_ours = sc.replace_rows(ours_text, our_log, placeholder)` |
| `scripts/spec_rows_merge_driver.py:148` | `stub_theirs = sc.replace_rows(theirs_text, their_log, placeholder)` |
| `src/__init__.py:12` | `# The pinned Tools tree, as a *fallback* import location for the shared` |
| `src/__init__.py:85` | `let the fallback finder install against a missing vendored tree and recurse` |
| `src/__init__.py:109` | `own, so the fallback stays scoped to what it is meant to serve.` |
| `src/__init__.py:145` | `"aliased copy, so retired modules cannot resolve and the fallback import "` |
| `src/__init__.py:155` | `The fallback exists to serve clusters that have been **wholly retired**, so` |
| `src/__init__.py:264` | `"""Append the fallback finder so retired child copies resolve upstream."""` |
| `src/api/auth/dependencies.py:110` | `# Fallback only for schema-missing errors (key_prefix column not yet migrated).` |
| `src/api/local_server.py:390` | `''assets/sidekick.svg''; the basename is tried as a fallback (#14258).` |
| `src/api/local_server.py:903` | `''/tools/impact-explorer'' page shows an honest fallback that names the` |
| `src/api/local_server.py:920` | `"/tools/impact-explorer page will show its fallback",` |
| `src/api/middleware/error_handler.py:116` | `# Exhaustive fallback: any exception type not listed above still produces a` |
| `src/api/rate_limit.py:37` | `default: Fallback limit string used when the variable is unset or` |
| `src/api/routes/about.py:8` | `fallback), satisfying the "one implementation" acceptance criterion.` |
| `src/api/routes/analysis_plots.py:61` | `"""Dashboard label for a plot type (fallback: title-cased id)."""` |
| `src/api/routes/chat_ws.py:263` | `# ── REST fallback endpoints ──────────────────────────────────────────` |
| `src/api/routes/golf_simulator.py:98` | `# Fallback to local` |
| `src/api/routes/launch_monitor_analytics.py:1077` | `fallback the desktop's ''json.dumps(..., default=str)'' uses` |
| `src/api/routes/matched_swings.py:79` | `def _safe_export_message(exc: Exception, fallback: str) -> str:` |
| `src/api/routes/matched_swings.py:86` | `temporary export directory, so they collapse to ''fallback'', which names` |
| `src/api/routes/matched_swings.py:89` | `return str(exc) if isinstance(exc, ValueError) else fallback` |
| `src/api/routes/motion_capture.py:260` | `# No silent fallback to another estimator (issue #7454).` |
| `src/api/routes/physics.py:706` | `# Should not reach here due to validator, but safety fallback` |
| `src/api/routes/putting_green.py:572` | `simulate_strike', rather than a separate closed-form heuristic, on the` |
| `src/api/server.py:177` | `# production mode is active with .env.example placeholder credentials.` |
| `src/api/services/analysis_service.py:593` | `"Missing timestamps: kinematic sequence requires explicit time array (no frame-index fallback allowed)"` |
| `src/api/services/analysis_service.py:665` | `Simple heuristic-based phase detection. For production use,` |
| `src/api/services/chat_service.py:250` | `"No chat backend available: failed to import the fallback "` |
| `src/api/services/chat_service.py:253` | `logger.exception("ChatService: could not create fallback adapter")` |
| `src/api/services/simulation_runs.py:157` | `"""Return recorder for run_id or fallback."""` |
| `src/api/services/simulation_runs.py:169` | `"""Return joint names for run_id or fallback."""` |
| `src/api/services/simulation_service.py:149` | `fallback = self._active_recorder or getattr(self, "_last_recorder", None)` |
| `src/api/services/simulation_service.py:150` | `return self._run_store.get_run_recorder(fallback, run_id=run_id)` |
| `src/api/utils/datetime_compat.py:14` | `# Fallback for Python < 3.11` |
| `src/api/utils/lazy_services.py:1` | `"""Lazy and fallback service helpers for the local API server."""` |
| `src/api/utils/lazy_services.py:29` | `"""Engine manager fallback used when optional engine imports are unavailable."""` |
| `src/api/versioning.py:34` | `except ImportError:  # pragma: no cover - Python <3.11 fallback` |
| `src/api/versioning.py:60` | `Semantic version string (e.g., "2.1.0", "1.0.0-beta", or "0.0.0" as fallback)` |
| `src/bunkershot3d/backends/mpm/driver.py:3` | `Uses discrete spheres as an approximation for granular media if MPM is unavailable.` |
| `src/bunkershot3d/backends/mpm/driver.py:104` | `# The authored timestep is a placeholder: run() overwrites` |
| `src/bunkershot3d/backends/prescribed_motion.py:4` | `fallback substituted a hard-coded 5.0 m/s impact velocity whenever the` |
| `src/bunkershot3d/ball/qualification.py:8` | `every parameter is a stated placeholder, and floors every launch verdict at` |
| `src/bunkershot3d/ball/regimes.py:22` | `splash.  A refusal, not a fallback: routing a direct strike through the` |
| `src/bunkershot3d/ball/splash.py:92` | `:data:'BALL_MOMENTUM_TRANSFER_EFFICIENCY', which is a stated placeholder with` |
| `src/bunkershot3d/ball/splash.py:170` | `been measured for a bunker shot, so this is a stated placeholder that scales` |
| `src/bunkershot3d/ball/splash.py:191` | `one does -- is a stated placeholder, not a calibration. Per issue #8616 no` |
| `src/bunkershot3d/ball/splash.py:385` | `"""The shipped placeholder values. Nothing here is a calibration."""` |
| `src/bunkershot3d/ball/splash.py:394` | `every other entry keeps its placeholder record. The note names the` |
| `src/bunkershot3d/ball/splash.py:440` | `placeholder = (` |
| `src/bunkershot3d/ball/splash.py:441` | `f"chosen placeholder, {transfer.efficiency:.3g} in a fully dense bed; "` |
| `src/bunkershot3d/ball/splash.py:450` | `source=placeholder,` |
| `src/bunkershot3d/ball/splash.py:469` | `source=f"chosen placeholder, {transfer.sand_ball_friction:.3g}",` |
| `src/bunkershot3d/metrics/divot.py:119` | `approximation here, and it is stated.` |
| `src/bunkershot3d/metrics/divot.py:124` | `The prismatic divot mass was an honest approximation for as long as it was a` |
| `src/bunkershot3d/metrics/divot.py:627` | `sole path. That was always an approximation and was always stated as one.` |
| `src/bunkershot3d/metrics/divot.py:629` | `It stopped being an adequate approximation when it became a *denominator*.` |
| `src/bunkershot3d/metrics/matched_camera_verification.py:150` | `fb = reason.strip() or f"F0 fallback, F1 unavailable ({st.value}; ADR-0032/0033)"` |
| `src/bunkershot3d/metrics/matched_camera_verification.py:151` | `lbl = "F0 (Dynamic RFT analytic fallback; F1 unavailable)"` |
| `src/bunkershot3d/solvers/capability.py:146` | `"no out-of-plane flow, cylinder ball approximation, no individual "` |
| `src/bunkershot3d/solvers/coefficients.py:51` | `identity rather than an approximation.` |
| `src/bunkershot3d/solvers/coefficients.py:557` | `fallback that borrows from the analogue instead.` |
| `src/bunkershot3d/solvers/mpm/ball.py:9` | `and an exact momentum ledger, so a circle is a polygonal approximation` |
| `src/bunkershot3d/solvers/mpm/order_of_accuracy.py:737` | `approximation of anything.  The comparison is therefore taken over a` |
| `src/bunkershot3d/solvers/mpm/verification.py:33` | `approximation to it.` |
| `src/bunkershot3d/solvers/mpm/verification.py:653` | `not an approximation to it.  ''n_yielded'' is reported so that claim` |
| `src/bunkershot3d/study/surrogate.py:205` | `hyperparameters. ''None'' uses a unit-variance heuristic.` |
| `src/bunkershot3d/study/surrogate.py:486` | `The supplied hyperparameters, or a unit-variance heuristic with` |
| `src/bunkershot3d/vandv/ledger.py:353` | `# not a placeholder or 'none' marker.` |
| `src/bunkershot3d/vandv/studies.py:291` | `''u_r = (1 - r^2) se_z''.  The delta-method step is an approximation` |
| `src/deployment/realtime/controller.py:131` | `#: commands zero torque as a safety fallback.` |
| `src/deployment/realtime/controller.py:523` | `"""Send a zero-torque command as a safety fallback.` |
| `src/deployment/safety/collision.py:263` | `# Fallback: simple kinematic chain` |
| `src/deployment/safety/monitor.py:868` | `This is a conservative, body-agnostic heuristic. A true per-body` |
| `src/deployment/teleoperation/devices.py:341` | `"""Keyboard and mouse input fallback.` |
| `src/deployment/teleoperation/interface.py:256` | `# Fallback: return zeros` |
| `src/deployment/teleoperation/interface.py:272` | `# Fallback` |
| `src/engines/Simscape_Multibody_Models/2D_Golf_Model/python/src/logger_utils.py:9` | `# Re-export from centralized module (includes fallback handling)` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/evaluate_matching_workflow.py:227` | `fallback = float(np.median(np.abs(finite))) if len(finite) else 1.0` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/evaluate_matching_workflow.py:228` | `return np.concatenate([np.abs(diffs), [fallback]])` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:296` | `fallback = output_dir / "frame_search_replay_metrics.json"` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:297` | `fallback.write_text(json.dumps(record, indent=2), encoding="utf-8")` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:298` | `return f"json:{fallback}"` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:312` | `5. Emits a canonical Metrics record (or JSON fallback).` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/run_matching_pareto_sweep.py:149` | `fallback = sorted(finite)[len(finite) // 2] if finite else 1.0` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/run_matching_pareto_sweep.py:150` | `return [*diffs, fallback]` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/run_matching_pareto_sweep.py:256` | `fallback=_float_or_none(summary.get("best_loss")),` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/run_matching_pareto_sweep.py:292` | `fallback: float / None,` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/run_matching_pareto_sweep.py:295` | `return fallback` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option2_nn_surrogate/surrogate.py:29` | `"""Placeholder. Replaced by 'from .config import SurrogateConfig' at impl time."""` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/fit_swing_python.py:25` | `except ImportError:  # pragma: no cover - fallback for ad-hoc imports` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:397` | `default: fallback ''n_joints'' to return when MATLAB cannot` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Motion Capture Plotter/starting_pose_core.py:23` | `# Add repo-root fallback for legacy usage where repo root is not on sys.path` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_data_core.py:298` | `# Fallback to largest variable (likely the data table)` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_data_core.py:301` | `f"Using fallback variable '{largest_var}' for {dataset_name}", stacklevel=2` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_data_core.py:556` | `# Placeholder for orientation data` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_opengl_renderer.py:860` | `face_normal = np.cross(shaft_direction, np.array([1, 0, 0]))  # Fallback` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/_viewer_3d_helpers.py:76` | `# If axes are same (invalid convention), fallback to identity` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_backend.py:74` | `reason = "matplotlib fallback explicitly requested"` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_backend.py:80` | `reason = "pyqtgraph.opengl unavailable; using matplotlib fallback"` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_tab.py:475` | `rate = 60.0  # fallback display rate` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/logger_utils.py:9` | `# Re-export from centralized module (includes fallback handling)` |
| `src/engines/myosuite_project_command_solve.py:180` | `fallback: GuardedCommandPlan,` |
| `src/engines/myosuite_project_command_solve.py:188` | `# Only explicit hard-criterion rejection may select an earlier fallback;` |
| `src/engines/myosuite_project_command_solve.py:192` | `return "fallback_guarded_rejection", fallback` |
| `src/engines/myosuite_project_command_solve.py:194` | `return "fallback_cancelled", fallback` |
| `src/engines/myosuite_project_command_solve.py:196` | `return "fallback_timeout", fallback` |
| `src/engines/myosuite_project_command_solve.py:197` | `if candidate.objective >= fallback.objective - 1e-9:` |
| `src/engines/myosuite_project_command_solve.py:198` | `return "fallback_guarded_no_benefit", fallback` |
| `src/engines/myosuite_project_command_solve.py:243` | `"""Admit fallback, search natively, then recompute and independently replay.` |
| `src/engines/myosuite_project_command_solve.py:251` | `Budget is cooperative and includes fallback/promotion overhead in measured` |
| `src/engines/myosuite_project_command_solve.py:252` | `elapsed time. Even cancellation requires a replayable admitted fallback.` |
| `src/engines/myosuite_project_command_solve.py:288` | `fallback = search.promote(` |
| `src/engines/myosuite_project_command_solve.py:298` | `status, selected = numerical.status, fallback` |
| `src/engines/myosuite_project_command_solve.py:305` | `fallback,` |
| `src/engines/myosuite_project_command_solve.py:312` | `cost(fallback.history)` |
| `src/engines/myosuite_project_command_solve.py:318` | `fallback,` |
| `src/engines/physics_engines/drake/python/full_body_fit.py:274` | `"""Refuse an unknown or placeholder source-capture digest (#10363)."""` |
| `src/engines/physics_engines/drake/python/full_body_model.py:966` | `fallback).  Postcondition: arrays in spec order, closure rows in` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:55` | `always works) and finite-differences only the *dynamics*. The fallback` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:149` | `(fallback path -- gradient through the *cost* stays analytic` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:234` | `fallback reason if any, etc.).` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:820` | `# Fallback: gradient through the cost only; finite-difference the` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:873` | `# Solver-blow-up fallback: return the initial guess with a` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/__init__.py:8` | `plus a screenshot PNG fallback.` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:16` | `fallback rendered with the ''Agg'' backend so the file is produced` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:171` | `The function *always* writes the PNG fallback so headless CI gets a` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:211` | `# Matplotlib fallback (always runs)` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:221` | `"""Render the PNG screenshot fallback.` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:361` | `failure (e.g. ''pydrake'' not installed). The PNG fallback ensures` |
| `src/engines/physics_engines/drake/python/src/drake_analysis.py:268` | `# Fallback` |
| `src/engines/physics_engines/drake/python/src/drake_gui_app.py:73` | `# Fallback classes` |
| `src/engines/physics_engines/drake/python/src/drake_gui_app.py:75` | `"""Placeholder for golf model parameters."""` |
| `src/engines/physics_engines/drake/python/src/drake_gui_app.py:82` | `"""Placeholder for golf swing diagram builder."""` |
| `src/engines/physics_engines/drake/python/src/drake_gui_sim.py:165` | `# Fallback to last body` |
| `src/engines/physics_engines/drake/python/src/drake_meshcat_sink.py:80` | `# Fallback: Cylinder approximation for Drake versions lacking MeshcatCone` |
| `src/engines/physics_engines/drake/python/src/drake_ui_mixin.py:415` | `# Fallback to UI limits if joint does not provide limits` |
| `src/engines/physics_engines/drake/python/src/manipulability.py:27` | `MultibodyPlant = object  # type: ignore[misc, assignment]  # dummy fallback` |
| `src/engines/physics_engines/drake/python/src/manipulability.py:28` | `Context = object  # type: ignore[misc, assignment]  # dummy fallback` |
| `src/engines/physics_engines/drake/python/src/manipulability.py:29` | `BodyIndex = object  # type: ignore[misc, assignment]  # dummy fallback` |
| `src/engines/physics_engines/drake/python/src/manipulability.py:30` | `JacobianWrtVariable = object  # type: ignore[misc, assignment]  # dummy fallback` |
| `src/engines/physics_engines/drake/python/src/manipulability.py:82` | `# Heuristic sort: Put club/hands first` |
| `src/engines/physics_engines/mujoco/docker/example_dynamic_stance.py:20` | `# Fallback: We can modify the 'suite.load' behavior by patching? No.` |
| `src/engines/physics_engines/mujoco/docker/example_dynamic_stance.py:48` | `# Heuristic to find the XML` |
| `src/engines/physics_engines/mujoco/docker/example_dynamic_stance.py:329` | `# Setup physics (with XML patching or fallback)` |
| `src/engines/physics_engines/mujoco/docker/example_golf_swing.py:215` | `# Heuristic matching` |
| `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/sim.py:195` | `# We use a robust fallback (High-Gain Matrix) that satisfies the LQR structure` |
| `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/sim.py:197` | `self.K = self._compute_gains(physics, fallback=True)` |
| `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/sim.py:200` | `def _compute_gains(self, physics: typing.Any, fallback: bool = False) -> np.ndarray:` |
| `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/sim.py:202` | `# Fallback: Diagonal PD matrix embedded in K` |
| `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/sim.py:244` | `# This linear approximation is only stable for small deviations` |
| `src/engines/physics_engines/mujoco/head_models.py:492` | `# Inertia tensor diagonal elements (box approximation)` |
| `src/engines/physics_engines/mujoco/python/appearance_layer.py:164` | `else:  # noise, or a file fallback that has no procedural form` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:134` | `"""Receding-horizon BoxFDDP with robust post-solve admission/fallback."""` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:142` | `fallback: Callable[[Array, float], Array],` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:154` | `or not callable(fallback)` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:175` | `self.fallback = fallback` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:212` | `safe = np.asarray(self.fallback(state.copy(), time_s), dtype=np.float64)` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:214` | `raise ValueError("BoxFDDP fallback input must be finite direct torque")` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:218` | `raise ValueError("BoxFDDP fallback violates native torque limits")` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:224` | `raise ValueError("BoxFDDP fallback violates next-state bounds")` |
| `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py:332` | `fallback=safe,` |
| `src/engines/physics_engines/mujoco/python/humanoid_launcher_analysis.py:56` | `# Fallback logging if parsing fails` |
| `src/engines/physics_engines/mujoco/python/motion_matching/_model_builder.py:73` | `# ''club_grip'' name. Fallback covers either spelling so callers always see` |
| `src/engines/physics_engines/mujoco/python/motion_matching/synthesize.py:137` | `# Identity fallback for any degenerate row.` |
| `src/engines/physics_engines/mujoco/python/motion_matching/viz/render_swing.py:174` | `instead of writing a PNG. Returns ''Path'' to a placeholder` |
| `src/engines/physics_engines/mujoco/python/motion_matching/viz/render_swing.py:399` | `# Use a placeholder under the output dir so the typed return is` |
| `src/engines/physics_engines/mujoco/python/motion_matching/viz/render_swing.py:401` | `placeholder = _resolve_output_path(options, "trajectory_overlay.viewer")` |
| `src/engines/physics_engines/mujoco/python/motion_matching/viz/render_swing.py:402` | `placeholder.write_text("interactive viewer launched\n")` |
| `src/engines/physics_engines/mujoco/python/motion_matching/viz/render_swing.py:403` | `return placeholder` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_advanced_controller.py:360` | `# Fallback to flat array approach for older MuJoCo versions` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_advanced_controller.py:412` | `# For now, use a simple approximation` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_core.py:62` | `# Fallback to flat array approach for older MuJoCo bindings` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_core.py:77` | `# Simple heuristic: Check for equality constraints` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_solver_mixin.py:80` | `# Fallback or error? For now log warning and treat as no task` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_osc_mixin.py:48` | `# Fallback to flat array approach` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py:95` | `# Fallback to flat arrays` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py:577` | `# Fallback: if we have "selected_actuator" and index matches?` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/force_glyphs.py:8` | `is supported as fallback).` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/physics_tab.py:64` | `self._default_model_index = 5  # advanced_biomech fallback` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/physics_tab.py:193` | `# Fallback default: advanced_biomech (index 5)` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/physics_tab.py:291` | `"actuators": ["Joint 1", "Joint 2"],  # Generic fallback` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/physics_tab.py:483` | `# Fallback to sync` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/manipulability.py:169` | `"""Heuristic to find relevant golf body names in the model."""` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/models_club_generation.py:289` | `# Inertia tensor diagonal elements (box approximation)` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/mujoco_version.py:56` | `f"Proceeding with fallback Jacobian handling.",` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:492` | `"""Heuristic legs/pelvis/torso/arms/club catalog for the loaded model."""` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/playback_control.py:185` | `frames_to_advance = 1.0  # Fallback` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/sim_widget.py:1045` | `"""Return a positive MuJoCo timestep with a stable fallback."""` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/verification.py:85` | `# Note: This is an approximation. MuJoCo uses semi-implicit integration.` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/video_export.py:119` | `codec = None  # Mp4Writer: H.264 first, mp4v fallback (#12947)` |
| `src/engines/physics_engines/mujoco/python/native_distributed_feedback.py:139` | `fallback=step.nominal_feedforward,` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:6` | `accepted only after an independent nonlinear native rollout beats fallback.` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:292` | `"""Accepted or fallback native command with explicit solver timing."""` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:461` | `fallback = np.zeros(2)` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:465` | `raise ValueError("native fallback is infeasible")` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:472` | `applied = fallback` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:501` | `fallback=fallback,` |
| `src/engines/physics_engines/mujoco/python/render_rig_settings.py:231` | `def _role_ratio(lights: tuple[Light, ...], role: str, fallback: float) -> float:` |
| `src/engines/physics_engines/mujoco/python/render_rig_settings.py:232` | `"""Compute key-to-''role'' diffuse luminance ratio, or return ''fallback''."""` |
| `src/engines/physics_engines/mujoco/python/render_rig_settings.py:236` | `return fallback` |
| `src/engines/physics_engines/mujoco/python/visual_layer.py:97` | `# geometric fallback below is only trusted when it looks grounded; otherwise` |
| `src/engines/physics_engines/myosuite/python/_simulation_core.py:99` | `logger.debug(f"Fallback state assignment failed: {fallback_error}")` |
| `src/engines/physics_engines/myosuite/python/_simulation_core.py:129` | `logger.debug(f"Fallback control assignment failed: {fallback_error}")` |
| `src/engines/physics_engines/myosuite/python/golfer_scene.py:126` | `return name in {"myobody.xml", "myoupperbody.xml"} or "placeholder" in name` |
| `src/engines/physics_engines/myosuite/python/golfer_scene.py:574` | `placeholder only when generation assets are absent (fail-closed note).` |
| `src/engines/physics_engines/myosuite/python/golfer_scene.py:614` | `logger.warning("myo_sim unavailable; falling back to placeholder MyoBody")` |
| `src/engines/physics_engines/myosuite/python/golfer_scene.py:630` | `"Vendored MyoBody placeholder MJCF — MS-51 myo_sim pin / generated "` |
| `src/engines/physics_engines/myosuite/python/motion_matching/provider.py:5` | `Never returns fabricated muscle activations or placeholder tensors. See AUDIT.md.` |
| `src/engines/physics_engines/myosuite/python/muscle_analysis.py:128` | `# Fallback: assume all actuators are muscles for MyoSuite` |
| `src/engines/physics_engines/myosuite/python/muscle_analysis.py:133` | `# Fallback: treat all as muscles` |
| `src/engines/physics_engines/myosuite/python/muscle_analysis.py:189` | `# Fallback: use control as proxy for activation` |
| `src/engines/physics_engines/myosuite/python/muscle_analysis.py:366` | `nv_int = 1  # Default fallback for completely mocked objects` |
| `src/engines/physics_engines/myosuite/python/muscle_analysis.py:372` | `# Handle mocked objects - return identity matrix as fallback` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:36` | `actions.  For robustness, a fallback pure-MuJoCo integration path is provided` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:186` | `MJCF XML string for direct MuJoCo fallback.` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:188` | `Path to MJCF file for direct MuJoCo fallback.` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:240` | `# Fallback dimensions from action space` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:351` | `# Fallback from observation` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:392` | `"""Run simulation via direct MuJoCo integration (fallback path)."""` |
| `src/engines/physics_engines/myosuite/python/replay.py:99` | `"""Embed retargeted coordinates into the placeholder MyoBody free-joint layout."""` |
| `src/engines/physics_engines/myosuite/python/replay.py:531` | `fallback = repo_root / "evidence/matched/driver_full_pinocchio/candidate.npz"` |
| `src/engines/physics_engines/myosuite/python/replay.py:532` | `if fallback.is_file():` |
| `src/engines/physics_engines/myosuite/python/replay.py:533` | `return fallback` |
| `src/engines/physics_engines/opensim/python/club_visuals.py:9` | `STL fallback, tapered shaft and grip), are written once as binary STL under` |
| `src/engines/physics_engines/opensim/python/motion_matching/prescribed_controller.py:17` | `UnavailableMode = Literal["raise", "fallback"]` |
| `src/engines/physics_engines/opensim/python/motion_matching/prescribed_controller.py:71` | `if unavailable not in ("raise", "fallback"):` |
| `src/engines/physics_engines/opensim/python/motion_matching/prescribed_controller.py:72` | `msg = "unavailable must be 'raise' or 'fallback'"` |
| `src/engines/physics_engines/opensim/python/motion_matching/prescribed_controller.py:180` | `if unavailable == "fallback":` |
| `src/engines/physics_engines/opensim/python/motion_matching/simulate.py:549` | `# Fallback: include any actuator whose name starts with "tau_"` |
| `src/engines/physics_engines/opensim/python/motion_matching/skeleton_dimension_audit.py:103` | `def _strip_ref(ref: str / None, fallback: str = "") -> str:` |
| `src/engines/physics_engines/opensim/python/motion_matching/skeleton_dimension_audit.py:107` | `return fallback` |
| `src/engines/physics_engines/opensim/python/motion_matching/skeleton_dimension_audit.py:163` | `par = _strip_ref(f.findtext("socket_parent"), fallback=bn)` |
| `src/engines/physics_engines/opensim/python/motion_matching/synthesize.py:283` | `# Fallback to the location named in OPENSIM_PARITY_SPEC §2.2.` |
| `src/engines/physics_engines/opensim/python/motion_matching/viz/__init__.py:27` | `The 2D plotters and the matplotlib fallback for the 3D plot are headless-` |
| `src/engines/physics_engines/opensim/python/motion_matching/viz/figures.py:85` | `:func:'render_with_opensim_visualizer' and returns a placeholder` |
| `src/engines/physics_engines/opensim/python/motion_matching/viz/figures.py:114` | `"""Matplotlib 3-D fallback for View 1 (always headless-safe)."""` |
| `src/engines/physics_engines/opensim/python/motion_matching/viz/figures.py:516` | `# Nothing usable came in; emit a single placeholder row so the` |
| `src/engines/physics_engines/opensim/python/msk_lift_model.py:94` | `#: Uniform height scaling is an approximation; OSL-3 passes measured segment` |
| `src/engines/physics_engines/opensim/python/msk_lift_muscles.py:386` | `# Fallback to standard phase fractions only when motion covers full cycle` |
| `src/engines/physics_engines/opensim/python/msk_lift_predictive_report.py:310` | `hardcoded fallback.` |
| `src/engines/physics_engines/opensim/python/msk_turn_targets.py:477` | `fallback = 0` |
| `src/engines/physics_engines/opensim/python/msk_turn_targets.py:496` | `fallback += 1` |
| `src/engines/physics_engines/opensim/python/msk_turn_targets.py:522` | `fallback_frames=fallback,` |
| `src/engines/physics_engines/opensim/python/muscle_analysis.py:468` | `# Placeholder implementation - full implementation needs SimTK API` |
| `src/engines/physics_engines/opensim/python/muscle_analysis.py:469` | `logger.warning("Grip constraint force computation: Placeholder implementation")` |
| `src/engines/physics_engines/opensim/python/native_qualification.py:37` | `"tendon_elasticity_equilibrium: stiff tendon approximation or equilibrium solver required for muscle-tendon units",` |
| `src/engines/physics_engines/opensim/python/opensim_force_torque.py:22` | `returns a placeholder (#11161, #10286), so grip is unavailable, not zero.` |
| `src/engines/physics_engines/opensim/python/opensim_force_torque.py:181` | `"OpenSim grip model is a placeholder (#11161, #10286): no constraint "` |
| `src/engines/physics_engines/opensim/python/opensim_golf/core.py:5` | `There is NO demo or fallback mode - if OpenSim is not available,` |
| `src/engines/physics_engines/opensim/python/opensim_golf/core.py:51` | `This class requires OpenSim to be properly installed. There is NO fallback` |
| `src/engines/physics_engines/opensim/python/opensim_golf/core.py:162` | `"""Return True - this class always uses OpenSim (no fallback)."""` |
| `src/engines/physics_engines/opensim/python/opensim_golf/fk.py:328` | `Use :func:'extract_clubhead_pose' instead. The original fallback` |
| `src/engines/physics_engines/opensim/python/opensim_gui.py:7` | `There is NO demo or fallback mode - if OpenSim is unavailable,` |
| `src/engines/physics_engines/opensim/python/opensim_gui.py:100` | `This GUI requires a valid OpenSim model file. There is NO fallback` |
| `src/engines/physics_engines/opensim/python/opensim_gui.py:410` | `# Status (no more "Demo Fallback" - only real status)` |
| `src/engines/physics_engines/opensim/python/opensim_gui.py:555` | `# Clear, informative error - not a silent fallback` |
| `src/engines/physics_engines/opensim/python/opensim_gui.py:665` | `"""Return fallback help text if markdown file is not found."""` |
| `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:534` | `replaces the previous O(nv) central-difference approximation, which was` |
| `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:639` | `"""Central-difference Jacobian fallback (legacy path, #7051).` |
| `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:719` | `Angular velocity approximation (3,) [rad]` |
| `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:376` | `"""Build the hoisted OpenSim Manager, or ''None'' for Euler fallback."""` |
| `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:470` | `"""Integrate one step with the hoisted Manager or Euler fallback."""` |
| `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:488` | `"""Manual Euler fallback for joint coordinates."""` |
| `src/engines/physics_engines/opensim/python/spine/muscle_model.py:13` | `curves of the source file.  This is a declared modelling approximation;` |
| `src/engines/physics_engines/opensim/python/spine/static_optimization.py:18` | `Muscle model (declared approximation).  Each muscle is evaluated natively with` |
| `src/engines/physics_engines/opensim/python/tour_matching/address.py:248` | `# Fallback to initial min_window_frames within candidate range` |
| `src/engines/physics_engines/opensim/python/tour_matching/model_variants.py:12` | `- UnsupportedCapabilityError: e.g. requesting unsupported features without silent fallback.` |
| `src/engines/physics_engines/opensim/python/tour_matching/model_variants.py:426` | `"""Assert capability is present; raises UnsupportedCapabilityError without silent fallback."""` |
| `src/engines/physics_engines/opensim/python/tour_matching/scale.py:127` | `"shoulder_r centroid (RShoulderBack fallback) to RElbowOut (shoulder-elbow)",` |
| `src/engines/physics_engines/opensim/python/tour_matching/scale.py:219` | `# Fallback to back marker alone` |
| `src/engines/physics_engines/opensim/python/tour_matching/scale.py:221` | `return d, f"{back_label} fallback to {elbow_label}"` |
| `src/engines/physics_engines/opensim/python/tour_matching/scale.py:225` | `return d, f"{top_label} fallback to {elbow_label}"` |
| `src/engines/physics_engines/opensim/python/tour_matching/view_package.py:633` | `# Save as animated gif or mp4 fallback` |
| `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_golfer.py:11` | `'feasible=False'; no synthetic-success fallback is ever returned.` |
| `src/engines/physics_engines/pinocchio/python/crocoddyl_action.py:17` | `approximation of the second-order term), which DDP tolerates. By default the` |
| `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py:50` | `# Try specific mappings if needed, or fallback` |
| `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py:64` | `# Generic fallback for scalar or simple arrays` |
| `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py:176` | `# Placeholder for embedded viewer` |
| `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py:239` | `# Real-time Plot Placeholder` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/swing_dataset_viewer.py:189` | `# MeshCat uses different camera control - this is a placeholder` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/club_target_adapter.py:48` | `# ClubTarget import w/ defensive local-stub fallback.` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/club_target_adapter.py:76` | `except ImportError:  # pragma: no cover - fallback for stripped-down checkouts` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/club_target_adapter.py:84` | `# stub fallback stays consistent with the upstream schema even when the` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/club_target_adapter.py:283` | `"""Fallback Shepperd's-method conversion (matches the shared helper)."""` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/fit_swing.py:508` | `sensitivity (a numerically stable approximation to the RK4 chain` |
| `src/engines/physics_engines/pinocchio/python/motion_training/dual_hand_ik_solver.py:394` | `"""Fallback IK solver using pure Pinocchio when Pink is not available.` |
| `src/engines/physics_engines/pinocchio/python/motion_training/dual_hand_ik_solver.py:407` | `"""Initialize fallback IK solver."""` |
| `src/engines/physics_engines/pinocchio/python/motion_training/dual_hand_ik_solver.py:554` | `"""Factory function to create IK solver (Pink or fallback).` |
| `src/engines/physics_engines/pinocchio/python/motion_training/dual_hand_ik_solver.py:563` | `IK solver instance (Pink-based or fallback)` |
| `src/engines/physics_engines/pinocchio/python/motion_training/dual_hand_ik_solver.py:568` | `logger.info("Pink not available, using fallback damped least-squares solver")` |
| `src/engines/physics_engines/pinocchio/python/native_candidate_viewer.py:125` | `"""Attach anatomical mesh or visible diagnostic fallback for a body solid."""` |
| `src/engines/physics_engines/pinocchio/python/native_candidate_viewer.py:161` | `"Failed to load mesh %s; using diagnostic fallback: %s",` |
| `src/engines/physics_engines/pinocchio/python/native_candidate_viewer.py:166` | `# Visible diagnostic fallback` |
| `src/engines/physics_engines/pinocchio/python/perturbation/analyzer.py:154` | `# Fallback to default golfer URDF in the same package` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/diff_ik.py:1` | `"""Pure-pinocchio differential inverse kinematics fallback.` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/diff_ik.py:5` | `fallback when ''pink'' is not importable, so that swing fitting and` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/diff_ik.py:102` | `# SE3 logarithm — small wrapper around pin.log6 with a numpy fallback.` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui.py:62` | `# Fallback for when script is run directly` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:447` | `This implementation returns a zero-force fallback to allow callers` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:454` | `Zero force vector [N] (3,) as fallback for unsupported contact queries.` |
| `src/engines/physics_engines/putting_green/python/_surface_analysis.py:55` | `# Convert to actual break distance (approximation)` |
| `src/engines/physics_engines/putting_green/python/_surface_geometry.py:62` | `# Fallback to linear interpolation` |
| `src/engines/simscape/adapter.py:100` | `"""Canonical 16-joint name list for GolfSwing3D_Kinetic (placeholder until #4006)."""` |
| `src/launchers/_dockable_resolution.py:50` | `f"legacy fallback ({mechanism}). Register an EmbeddableTool "` |
| `src/launchers/_launcher_navigation_ui.py:97` | `# Last-resort fallback: any QIcon (even with a tinted blank` |
| `src/launchers/about_dialog.py:7` | `finally a hardcoded fallback.` |
| `src/launchers/assets/generate_tile_images.py:2` | `"""Generate placeholder tile images for the Golf Modeling Suite Launcher.` |
| `src/launchers/chat_history/chat_history_service.py:66` | `"""Diagnostic placeholder for discovered shared chat capability.` |
| `src/launchers/chat_history/chat_history_service.py:164` | `history service, returns a diagnostic placeholder instead of silently` |
| `src/launchers/chat_history/chat_history_service.py:364` | `# Optional shared chat condensation API (with graceful fallback)` |
| `src/launchers/cross_engine_dashboard.py:179` | `# overlapping traces.  Sphere is the default fallback.` |
| `src/launchers/cross_engine_dashboard.py:194` | `# Stable fallback — wraps modulo 10 for any unknown engine.` |
| `src/launchers/cross_engine_dashboard.py:208` | `logger.debug("PresetLibrary.default() unavailable; using fallback style")` |
| `src/launchers/cross_engine_dashboard.py:465` | `"""Return Matplotlib bindings, preserving no-Matplotlib GUI fallback."""` |
| `src/launchers/cross_engine_dashboard_stubs.py:1` | `"""Fallback engines for the cross-engine dashboard.` |
| `src/launchers/custom_title_bar.py:12` | `IconColorizer = None  # Fallback` |
| `src/launchers/custom_title_bar.py:38` | `# Ultimate fallback: neutral near-black / neutral gray without pinning` |
| `src/launchers/desktop_shortcuts.py:107` | `# Fallback to home` |
| `src/launchers/docker_dialog.py:182` | `# Unknown profile (e.g. legacy hardcoded fallback name) —` |
| `src/launchers/docker_manager.py:33` | `"""Get the base docker command, using WSL fallback on Windows if needed.` |
| `src/launchers/docker_manager.py:48` | `logger.debug("Docker resolved to 'wsl docker' fallback")` |
| `src/launchers/docker_manager.py:284` | `# Fallback to posix path (forward slashes)` |
| `src/launchers/embedded_tool_bootstrap.py:30` | `# Tool adapter modules that self-register on import. Kept as a fallback for` |
| `src/launchers/embedded_tool_bootstrap.py:101` | `"""Return entry-point adapters plus fallback adapters without duplicates."""` |
| `src/launchers/exercise_dashboard.py:41` | `"""Create an actionable fallback when an optional engine cannot start."""` |
| `src/launchers/exercise_dashboard.py:81` | `# Fallback for UI if engines aren't discovered correctly in tests` |
| `src/launchers/external_tools_adapter.py:108` | `# Unavailable-tool placeholder` |
| `src/launchers/external_tools_adapter.py:113` | `"""Placeholder widget shown when an external tool cannot be loaded."""` |
| `src/launchers/external_tools_adapter.py:150` | `"""No-op cleanup for the placeholder."""` |
| `src/launchers/external_tools_adapter.py:154` | `"""Window wrapper for the unavailable tool placeholder."""` |
| `src/launchers/external_tools_adapter.py:181` | `QMainWindow wrapping the tool widget, or an error placeholder.` |
| `src/launchers/external_tools_adapter.py:209` | `static "GUI placeholder" label on ''ImportError'' (issue #8883). The` |
| `src/launchers/feature_menu.py:132` | `fallback = getattr(launcher, "open_sidekick_tab", None)` |
| `src/launchers/feature_menu.py:133` | `if callable(fallback):` |
| `src/launchers/feature_menu.py:134` | `fallback(tool_id)` |
| `src/launchers/feature_menu.py:164` | `# Best-effort fallback to the generic preferences dialog.` |
| `src/launchers/help_dialogs.py:238` | `# rule table below is only a legacy fallback for ids that predate` |
| `src/launchers/help_dialogs.py:295` | `# Fallback: engine-specific README files.` |
| `src/launchers/integrations_health_window.py:36` | `"""Build the launcher-owned fallback panel for stale/missing Tools widgets."""` |
| `src/launchers/launcher_constants.py:29` | `# Allow environment variable override for REPOS_ROOT, fallback to relative path` |
| `src/launchers/launcher_dialogs.py:438` | `# Fallback if no workspace_tabs available` |
| `src/launchers/launcher_dialogs.py:521` | `# If neither docker nor wsl is checked, fallback to Windows (Default)` |
| `src/launchers/launcher_dialogs.py:575` | `# If neither docker nor wsl is checked, fallback to Windows (Default)` |
| `src/launchers/launcher_dialogs.py:628` | `# If neither docker nor wsl is checked, fallback to Windows (Default)` |
| `src/launchers/launcher_layout_manager.py:440` | `# Legacy fallback for models without launcher metadata` |
| `src/launchers/launcher_layout_manager.py:666` | `"""Resolve the scroll viewport width for ''grid_layout'' (800 fallback)."""` |
| `src/launchers/launcher_layout_manager.py:667` | `available_width: int / float = 800  # fallback` |
| `src/launchers/launcher_model_handlers.py:177` | `hard-coded ''script_path'' in the handler table is only a fallback for` |
| `src/launchers/launcher_model_handlers.py:593` | `# But we can modify launch_script to take args, or just use the environment variable fallback.` |
| `src/launchers/launcher_model_handlers.py:1060` | `# NOTE (#8030): ''script_path'' here is only the fallback used when a model` |
| `src/launchers/launcher_orchestrator.py:38` | `"""Initialize the model registry from startup results or lazy fallback.` |
| `src/launchers/launcher_orchestrator.py:40` | `The lazy fallback runs only when *no* results were supplied. Results` |
| `src/launchers/launcher_orchestrator.py:63` | `"""Initialize the engine manager from startup results or lazy fallback.` |
| `src/launchers/launcher_sidekick_sidebar.py:285` | `"""Import the Sidekick sidebar module, trying multiple fallback paths."""` |
| `src/launchers/launcher_simulation.py:965` | `# Fallback to separate process launch if tool is not registered or failed` |
| `src/launchers/launcher_simulation.py:1064` | `# Fallback to subprocess if not registered or failed` |
| `src/launchers/launcher_theme.py:75` | `# Fallback minimal dark style if theme system unavailable` |
| `src/launchers/launcher_theme.py:231` | `fallback = QAction("(Theme system unavailable)", self.launcher)` |
| `src/launchers/launcher_theme.py:232` | `fallback.setEnabled(False)` |
| `src/launchers/launcher_theme.py:233` | `theme_menu.addAction(fallback)` |
| `src/launchers/launcher_theme.py:269` | `fallback = QAction("(Theme system unavailable)", self)` |
| `src/launchers/launcher_theme.py:270` | `fallback.setEnabled(False)` |
| `src/launchers/launcher_theme.py:271` | `typography_menu.addAction(fallback)` |
| `src/launchers/library_widget.py:4` | `metadata extraction, SQLite indexing, and a placeholder for future document chat.` |
| `src/launchers/library_widget.py:265` | `# Document chat placeholder. Phase 3 is tracked in` |
| `src/launchers/library_widget.py:296` | `def color(attr: str, fallback: str) -> str:` |
| `src/launchers/library_widget.py:298` | `return str(colors.get(attr, fallback))` |
| `src/launchers/library_widget.py:299` | `return str(getattr(colors, attr, fallback))` |
| `src/launchers/library_widget.py:368` | `# Fallback if quotes are unbalanced` |
| `src/launchers/mcp_servers_preferences.py:26` | `# Regex that matches a valid env-var placeholder like ${MY_VAR_123}` |
| `src/launchers/mcp_servers_preferences.py:62` | `- Every env-var value must be a ''${VAR_NAME}'' placeholder.` |
| `src/launchers/mcp_servers_preferences.py:124` | `env-var value is not a ''${VAR_NAME}'' placeholder.` |
| `src/launchers/mcp_servers_preferences.py:177` | `"""Raise ValueError if any env value is not a ${VAR} placeholder."""` |
| `src/launchers/mcp_servers_preferences.py:181` | `f"Env var '{key}' value must be a placeholder like "` |
| `src/launchers/model_card.py:1017` | `# Update no-image fallback` |
| `src/launchers/model_card_maturity.py:135` | `# A placeholder widget (unlike a spacer item or empty layout) is not` |
| `src/launchers/model_card_maturity.py:137` | `placeholder = QWidget()` |
| `src/launchers/model_card_maturity.py:138` | `placeholder.setFixedHeight(reserved_chip_height(colors, point_size))` |
| `src/launchers/model_card_maturity.py:139` | `placeholder.setStyleSheet("background: transparent;")` |
| `src/launchers/model_card_maturity.py:140` | `layout.addWidget(placeholder)` |
| `src/launchers/model_card_skeleton.py:1` | `"""Skeleton placeholder card widget for launcher loading state (issue #8906)."""` |
| `src/launchers/onboarding_dialog.py:94` | `logger.warning("Onboarding card copy unavailable; using fallback")` |
| `src/launchers/onboarding_dialog.py:202` | `# Subtitle — uses placeholder-text palette role (theme-aware)` |
| `src/launchers/preferences/terminal_section.py:26` | `The fallback list contains generic host shells (cmd / powershell /` |
| `src/launchers/preferences/terminal_section.py:33` | `"Sidekick terminal package not available — using fallback shell list"` |
| `src/launchers/preferences/terminal_section.py:39` | `except Exception as exc:  # noqa: BLE001 — fallback must not crash prefs` |
| `src/launchers/preferences/terminal_section.py:40` | `logger.warning("discover_shells() raised %r — using fallback list", exc)` |
| `src/launchers/task_launch_truthfulness.py:9` | `4. Prevents placeholder/example execution from reporting success.` |
| `src/launchers/task_launch_truthfulness.py:163` | `"an explicit error in the report pane rather than a blank or placeholder window."` |
| `src/launchers/tools_repo_path.py:10` | `3. Sibling-walk discovery as a dev-mode fallback that logs a clear warning` |
| `src/launchers/tools_repo_path.py:148` | `An explicit checkout is validated before any fallback is considered.` |
| `src/launchers/upstream_drift_launcher.py:623` | `# renders placeholder SkeletonCards while self.loading is True, so if` |
| `src/motion_capture/opencap_ingest/augmenter.py:9` | `When running in synthetic or fallback mode, markers are synthesized using` |
| `src/motion_capture/opencap_ingest/augmenter.py:311` | `Synthetic fallback or dry-run execution is labelled ''synthetic'' with` |
| `src/motion_capture/reconstruct/temporal.py:170` | `else:  # banded approximation for long takes` |
| `src/motion_capture/reference/error_budget.py:463` | `f"Unknown or unsupported unit {cell.unit!r} for fallback guidance rule. "` |
| `src/motion_capture/reference/fit_catalog.py:134` | `"reason": "Bundled myobody/myoupperbody are labeled placeholder models, not MyoSuite anatomy.",` |
| `src/motion_capture/reference/fitting.py:26` | `approximation explicitly retained in the profile's notes.` |
| `src/motion_capture/reference/force_alignment.py:302` | `"""Load ForceTorqueSeries from trace HDF5 group or declared fallback root wrench."""` |
| `src/motion_capture/reference/urdf_models.py:66` | `engine fallback is substituted. URDF XML is parsed by the shared parser.` |
| `src/motion_capture/rig/ingest.py:88` | `# construction, while class attributes remain the fallback.` |
| `src/motion_capture/rig/ingest.py:129` | `# row keeps its shape with a (0, 0) placeholder and confidence 0.0:` |
| `src/motion_capture/rig/plan.py:4` | `named views to camera *identities* (USB serial, or the port-path fallback for` |
| `src/research/mpc/controller.py:455` | `# Q-function approximation` |
| `src/research/multi_robot/coordination.py:475` | `# Interpolate rotation (SLERP approximation)` |
| `src/research/multi_robot/coordination.py:508` | `# nlerp-fallback threshold live in exactly one place (issue #7707).` |
| `src/robotics/contact/friction_cone.py:34` | `num_sides: Number of sides for linearized approximation.` |
| `src/robotics/contact/friction_cone.py:112` | `Creates a polyhedral approximation of the friction cone` |
| `src/robotics/contact/friction_cone.py:178` | `"""Inscribed (inner) polyhedral approximation A @ f <= b of the friction cone.` |
| `src/robotics/contact/friction_cone.py:188` | `num_faces: Number of faces in polyhedral approximation (must be >= 3).` |
| `src/robotics/core/types.py:32` | `"""Friction cone approximation method."""` |
| `src/robotics/core/types.py:35` | `LINEARIZED_4 = auto()  # 4-sided pyramid approximation` |
| `src/robotics/core/types.py:36` | `LINEARIZED_8 = auto()  # 8-sided pyramid approximation` |
| `src/robotics/core/types.py:37` | `LINEARIZED_16 = auto()  # 16-sided pyramid approximation` |
| `src/robotics/locomotion/zmp_computer.py:312` | `# No silent fallback -- caller must provide COM or use a HumanoidCapable engine` |
| `src/robotics/planning/collision/_primitive_shapes.py:454` | `Uses a simple heuristic - point should be on the "inside"` |
| `src/robotics/planning/collision/_primitive_shapes.py:460` | `# Simple heuristic: point is inside if closer to center than` |
| `src/robotics/planning/motion/_tree_index.py:10` | `try:  # SciPy is a project dependency, but keep the vector path as fallback.` |
| `src/robotics/sensing/force_torque_sensor.py:321` | `# Using r = (f x tau) / /f/^2 as approximation` |
| `src/robotics/sensing/noise_models.py:199` | `# Simple first-order IIR approximation` |
| `src/shared/python/_seam_redirect.py:124` | `built the half-UpstreamDrift, half-Tools package the vendored fallback` |
| `src/shared/python/ai/adapters/anthropic_adapter.py:279` | `# Static fallback catalogue used when the live API is unreachable.` |
| `src/shared/python/ai/adapters/anthropic_adapter.py:301` | `except Exception:  # noqa: BLE001 - any provider failure → fallback` |
| `src/shared/python/ai/adapters/cli_provider_setup.py:222` | `safely render a fallback card.` |
| `src/shared/python/ai/adapters/gemini_adapter.py:58` | `# available on SDK 0.5+. We import it conditionally so the legacy fallback` |
| `src/shared/python/ai/adapters/gemini_adapter.py:81` | `# Global re-configure lock used by the legacy fallback. A module-level` |
| `src/shared/python/ai/adapters/gemini_adapter.py:130` | `# Legacy fallback: re-apply configure() under a lock before each` |
| `src/shared/python/ai/adapters/ollama_adapter.py:444` | `fallback = next(` |
| `src/shared/python/ai/adapters/ollama_adapter.py:452` | `fallback,` |
| `src/shared/python/ai/adapters/ollama_adapter.py:454` | `self._model = fallback` |
| `src/shared/python/ai/adapters/ollama_adapter.py:456` | `f"Configured model not installed; using '{fallback}' instead. "` |
| `src/shared/python/ai/adapters/openai_adapter.py:334` | `except Exception:  # noqa: BLE001 - any provider failure → fallback` |
| `src/shared/python/ai/adapters/rust_adapter.py:65` | `# Wall-clock budget for the headless threaded streaming fallback. Bounds` |
| `src/shared/python/ai/adapters/rust_adapter.py:344` | `logger.exception("Rust fallback error")` |
| `src/shared/python/ai/adapters/rust_adapter.py:362` | `"""Stream via a plain daemon thread (headless / no PyQt6 fallback)."""` |
| `src/shared/python/ai/adapters/rust_adapter.py:397` | `logger.exception("Rust fallback error")` |
| `src/shared/python/ai/cli_providers/discovery.py:45` | `Used as a fallback signal: a user who has the provider installed` |
| `src/shared/python/ai/gui/assistant/panel.py:292` | `def _get(key, fallback):` |
| `src/shared/python/ai/gui/assistant/panel.py:294` | `return colors.get(key, fallback)` |
| `src/shared/python/ai/gui/assistant/panel.py:295` | `return getattr(colors, key, fallback)` |
| `src/shared/python/ai/gui/assistant/transcript.py:123` | `def _get(key, fallback):` |
| `src/shared/python/ai/gui/assistant/transcript.py:125` | `return colors.get(key, fallback)` |
| `src/shared/python/ai/gui/assistant/transcript.py:126` | `return getattr(colors, key, fallback)` |
| `src/shared/python/ai/gui/assistant_panel.py:346` | `def _get(key: str, fallback: Any) -> Any:` |
| `src/shared/python/ai/gui/assistant_panel.py:348` | `return color_source.get(key, fallback)` |
| `src/shared/python/ai/gui/assistant_panel.py:349` | `return getattr(color_source, key, fallback)` |
| `src/shared/python/ai/gui/assistant_widgets.py:130` | `def _get(key: str, fallback: Any) -> Any:` |
| `src/shared/python/ai/gui/assistant_widgets.py:132` | `return color_source.get(key, fallback)` |
| `src/shared/python/ai/gui/assistant_widgets.py:133` | `return getattr(color_source, key, fallback)` |
| `src/shared/python/ai/integrations/obsidian.py:65` | `"""Return the active vault root, honoring the env-var fallback.` |
| `src/shared/python/ai/integrations/obsidian.py:127` | `"""Return the active vault root, honoring env-var fallback.` |
| `src/shared/python/ai/mcp/config_io.py:54` | `f"Malformed environment-variable placeholder in MCP server "` |
| `src/shared/python/ai/mcp/config_writer.py:47` | `ValueError: If *value* contains an unterminated/empty placeholder.` |
| `src/shared/python/ai/mcp/config_writer.py:53` | `f"Malformed environment-variable placeholder in MCP server env "` |
| `src/shared/python/ai/mcp/config_writer.py:146` | `# Pre-flight env placeholder check so the writer fails loudly on bad input.` |
| `src/shared/python/ai/mcp/notebooklm_server.py:365` | `# Default stub advertises a single placeholder resource.` |
| `src/shared/python/ai/mcp/presets.py:24` | `optionally that every required env var has a concrete value (no placeholder` |
| `src/shared/python/ai/mcp/presets.py:335` | `''required_env'' value is still a ''${VAR}'' placeholder.` |
| `src/shared/python/ai/mcp/presets.py:363` | `f"(got placeholder {value!r})"` |
| `src/shared/python/ai/not_implemented_payload.py:22` | `"Placeholder metadata may not override the verdict keys "` |
| `src/shared/python/ai/not_implemented_payload.py:38` | `"A placeholder capability must report an honest failure.",` |
| `src/shared/python/ai/sample_tools.py:33` | `# The verdict keys a placeholder result must carry. Metadata may not set them:` |
| `src/shared/python/ai/sample_tools.py:50` | `so a new placeholder cannot hand-roll a dishonest dict.` |
| `src/shared/python/ai/sample_tools.py:72` | `"Placeholder metadata may not override the verdict keys "` |
| `src/shared/python/ai/sample_tools.py:90` | `"A placeholder tool result must report an honest failure.",` |
| `src/shared/python/ai/system_prompts.py:77` | `# Fallback for unknown contexts` |
| `src/shared/python/ai/thread_condensation.py:7` | `- :func:'estimate_token_count' — rough heuristic (total chars / 4) for UI display.` |
| `src/shared/python/ai/thread_condensation.py:132` | `Uses the rough heuristic: ''total_characters // 4'', consistent with the` |
| `src/shared/python/ai/thread_condensation.py:133` | `heuristic already used in :class:'~src.shared.python.ai.types.ConversationContext'.` |
| `src/shared/python/ai/tool_registry.py:626` | `"""Placeholder handler for MCP-sourced tools.` |
| `src/shared/python/ai/workflow_engine.py:60` | `FALLBACK = auto()  # Try alternate approach` |
| `src/shared/python/ai/workflow_engine.py:623` | `# For RETRY, ASK_USER, FALLBACK - return result for caller to handle` |
| `src/shared/python/analysis/cross_engine.py:209` | `engine was instantiated; a stub fallback is always tagged` |
| `src/shared/python/analysis/dataclasses.py:101` | `"injury threshold). The default heuristic provider is not inverse dynamics."` |
| `src/shared/python/analysis/orchestrator.py:438` | `"""Build an empty PlotData that carries a placeholder message."""` |
| `src/shared/python/analysis/phase_detection.py:225` | `# Fallback or raise error? For now, we assume it's mixed in.` |
| `src/shared/python/anthropometrics/addbiomechanics_priors.py:190` | `session_id = _session_id_from_payload(payload, fallback=subject.subject_id)` |
| `src/shared/python/anthropometrics/addbiomechanics_priors.py:198` | `session_id = _session_id_from_payload(payload, fallback=subject.subject_id)` |
| `src/shared/python/anthropometrics/addbiomechanics_priors.py:351` | `def _session_id_from_payload(payload: Mapping[str, Any], *, fallback: str) -> str:` |
| `src/shared/python/anthropometrics/addbiomechanics_priors.py:356` | `return fallback` |
| `src/shared/python/anthropometrics/estimators/from_mocap.py:174` | `# monotonically-increasing placeholder to satisfy contracts.` |
| `src/shared/python/anthropometrics/readers/mjcf_body.py:137` | `"""Resolve the segment name from <body name=...> or vendor fallback."""` |
| `src/shared/python/anthropometrics/readers/mjcf_body.py:142` | `fallback = inertial.get(_UD_NAME)` |
| `src/shared/python/anthropometrics/readers/mjcf_body.py:143` | `if fallback and fallback.strip():` |
| `src/shared/python/anthropometrics/readers/mjcf_body.py:144` | `return fallback.strip()` |
| `src/shared/python/anthropometrics/readers/mjcf_body.py:146` | `"MJCF body has no name attribute and no ud:name vendor fallback; "` |
| `src/shared/python/anthropometrics/ui/segment_properties_panel.py:22` | `"no selection" state — every value field shows the placeholder` |
| `src/shared/python/anthropometrics/ui/segment_properties_panel.py:196` | `"""Reset every label to the empty/placeholder state."""` |
| `src/shared/python/app_state/_state_logger.py:66` | `"""Record a fallback/degraded-mode activation.` |
| `src/shared/python/app_state/_state_logger.py:70` | `reason: Why the fallback was triggered.` |
| `src/shared/python/app_state/_state_logger.py:72` | `self.log_event("fallback", {"component": component, "reason": reason})` |
| `src/shared/python/biomechanics/fsp_integration.py:10` | `SVD fallback is used automatically so tests always pass without a Maturin` |
| `src/shared/python/biomechanics/fsp_integration.py:46` | `logger.debug("upstream_physics.fsp not available -- using NumPy SVD fallback")` |
| `src/shared/python/biomechanics/fsp_integration.py:50` | `# Plane fallback type (mirrors Rust Plane attributes)` |
| `src/shared/python/biomechanics/fsp_integration.py:79` | `"""Fit a best-fit plane to *pts* (N, 3) using Rust SVD or NumPy fallback.` |
| `src/shared/python/biomechanics/fsp_integration.py:97` | `# Pure-NumPy SVD fallback` |
| `src/shared/python/biomechanics/fsp_integration.py:142` | `# NumPy fallback: project target_line onto the plane and measure azimuth.` |
| `src/shared/python/biomechanics/fsp_integration.py:214` | `2. Velocity heuristic -- find the frame with the maximum clubhead` |
| `src/shared/python/biomechanics/fsp_integration.py:244` | `# Strategy 2: velocity heuristic` |
| `src/shared/python/biomechanics/fsp_integration.py:254` | `"detect_md_mf_window: velocity heuristic, impact=%d, window=%d->%d",` |
| `src/shared/python/biomechanics/fsp_integration.py:269` | `joint with maximum velocity (dynamic fallback).` |
| `src/shared/python/biomechanics/fsp_integration.py:325` | `# Target line heuristic: direction from first to last clubhead point` |
| `src/shared/python/biomechanics/fsp_integration.py:430` | `# Dynamic fallback: first value that looks like a 3-D position` |
| `src/shared/python/biomechanics/grf_cop_filtering.py:109` | `"""Provenance record for dual-pass Butterworth wrench filtering or raw fallback."""` |
| `src/shared/python/biomechanics/muscle_equilibrium.py:181` | `# Fallback to python solver on failure` |
| `src/shared/python/biomechanics/muscle_equilibrium.py:262` | `This is an approximation. For exact v_CE, solve the implicit` |
| `src/shared/python/biomechanics/muscle_equilibrium.py:299` | `f"  Returning zero velocity as fallback.\\n"` |
| `src/shared/python/biomechanics/rust_muscle.py:9` | `If the Rust wheel is not installed, a graceful fallback to the existing` |
| `src/shared/python/biomechanics/rust_muscle.py:238` | `# Python fallback` |
| `src/shared/python/biomechanics/rust_muscle.py:340` | `# Python fallback: a' then F then tau.` |
| `src/shared/python/biomechanics/ztcf.py:225` | `approximation and is NOT a physical joint reaction force even for a` |
| `src/shared/python/biomechanics/ztcf.py:231` | `"compute_ztcf_forces is a legacy diagnostic placeholder and is deprecated. "` |
| `src/shared/python/body_part_viz/anatomical_visuals.py:49` | `semantic_body: str, missing_file: str = "fallback.stl"` |
| `src/shared/python/body_part_viz/anatomical_visuals.py:51` | `"""Generate a highly-visible diagnostic fallback binding (bright magenta)."""` |
| `src/shared/python/body_part_viz/asset_library.py:74` | `# Final fallback: source-checkout layout.` |
| `src/shared/python/body_part_viz/mujoco_segment_group_catalog.py:1` | `"""Heuristic ''SegmentGroupCatalog'' from MuJoCo body names (golf humanoid)."""` |
| `src/shared/python/body_part_viz/renderers/pyqtgl_renderer.py:32` | `pyqtgraph_opengl_module = Any  # placeholder for type checkers` |
| `src/shared/python/body_part_viz/renderers/pyqtgl_renderer.py:62` | `from matplotlib.colors import to_rgba  # noqa: PLC0415 - lightweight fallback for named colors` |
| `src/shared/python/body_part_viz/shapes/_mesh_decimation.py:8` | `pipeline (volume preservation, primitive-fit ratios, hybrid fallback to` |
| `src/shared/python/body_part_viz/shapes/_mesh_decimation.py:11` | `uniform fallback over voxel-remeshing on failure. The contracts are` |
| `src/shared/python/body_part_viz/shapes/_mesh_decimation.py:71` | `"""Uniform fallback: keep every k-th face, then drop unused vertices.` |
| `src/shared/python/calc_backend/contracts/pressure_drop.py:27` | `"If omitted, Sutherland air approximation is used (air only)."` |
| `src/shared/python/calc_backend/contracts/pressure_drop_v2.py:69` | `"If omitted, Sutherland air approximation is used (air only). "` |
| `src/shared/python/calc_backend/health.py:187` | `# This is a placeholder for application-specific state checks` |
| `src/shared/python/calc_backend/models/pressure_drop.py:33` | `If omitted, Sutherland air approximation is used. Optional, > 0.` |
| `src/shared/python/calc_backend/models/pressure_drop.py:65` | `"If omitted, Sutherland air approximation is used (air only)."` |
| `src/shared/python/calc_backend/routers/syngas_water.py:98` | `"""Basic fallback when full calculator is not available.` |
| `src/shared/python/calc_backend/routers/syngas_water.py:101` | `the fallback path cannot silently drift from the authoritative values` |
| `src/shared/python/calc_backend/tests/test_calc_backend.py:1141` | `"""Very rough pipe → a_val + b_val could be ≤ 0 triggering ValueError fallback."""  # noqa: E501` |
| `src/shared/python/calc_backend/tests/test_calc_backend_gaps.py:6` | `fallback (line 43)` |
| `src/shared/python/calc_backend/tests/test_calc_backend_gaps.py:34` | `(power_func fallback when profile is not constant/linear_ramp/step).` |
| `src/shared/python/calc_backend/tests/test_calc_backend_gaps.py:76` | `# Should not raise; fallback just returns power_w for all t` |
| `src/shared/python/calc_backend/tests/test_scrubber_convergence_3181.py:21` | `The historical placeholder divided liquid flow against an assumed` |
| `src/shared/python/chat/_chat_dock_widget_qt.py:685` | `Lazy fallback covers code paths (e.g. tests building a bare stand-in` |
| `src/shared/python/chat/_qt/streaming.py:209` | `"""Refresh Send button + input placeholder + preview panel."""` |
| `src/shared/python/chat/_qt/terminal_mode.py:111` | `placeholder = (` |
| `src/shared/python/chat/_qt/terminal_mode.py:114` | `self._input_edit.setPlaceholderText(placeholder)` |
| `src/shared/python/chat/_quick_bar_theme.py:19` | `Satisfies both the local fallback and any future ''_theme_protocol''` |
| `src/shared/python/chat/_quick_bar_theme.py:74` | `logger.debug("Theme manager unavailable, using fallback colors")` |
| `src/shared/python/chat/_quick_bar_theme.py:83` | `Each canonical key keeps a hardcoded hex fallback so the bar is always` |
| `src/shared/python/chat/_theme_protocol.py:8` | `:class:'ThemeProviderProtocol'. A :class:'_DefaultDarkTheme' fallback is` |
| `src/shared/python/chat/_theme_protocol.py:50` | `"""Fallback theme used when no provider is injected.` |
| `src/shared/python/chat/condensation/contracts.py:60` | `removed_tokens_estimate: Heuristic count of tokens removed from` |
| `src/shared/python/chat/condensation/strategy.py:10` | `placeholder that is deterministic and LLM-free.` |
| `src/shared/python/chat/condensation/strategy.py:36` | `"""Deterministic LLM-free fallback summariser.` |
| `src/shared/python/chat/condensation/strategy.py:40` | `placeholder; production callers can inject a real summariser.` |
| `src/shared/python/chat/condensation/tokens.py:4` | `''len(text) // 4'' heuristic which is the canonical OpenAI rule-of-thumb` |
| `src/shared/python/chat/condensation/tokens.py:14` | `"""Heuristic estimate of tokens (''len // 4'') for any string."""` |
| `src/shared/python/chat/quick_bar.py:301` | `# Show truncated response in placeholder` |
| `src/shared/python/chat/router_factory.py:112` | `# ── REST fallback endpoints ──────────────────────────────────────` |
| `src/shared/python/chat/tests/test_credentials.py:6` | `- Environment variable fallback` |
| `src/shared/python/chat/tests/test_credentials.py:145` | `# ── Env var fallback tests ───────────────────────────────────────────` |
| `src/shared/python/config/model_source_providers.py:280` | `fallback = Path(fallback_path)` |
| `src/shared/python/config/model_source_providers.py:281` | `candidate = fallback if fallback.is_absolute() else source_root / fallback` |
| `src/shared/python/config/settings.py:15` | `/ Fallback secret key        / env: SECRET_KEY                     / env var  /` |
| `src/shared/python/config/standard_models.py:138` | `mesh download fails, empty placeholder STL files are written` |
| `src/shared/python/config/standard_models.py:274` | `"""Write empty placeholder STL files (dev-only stub geometry).` |
| `src/shared/python/contracts.py:257` | `"""Try to evaluate a precondition, using argument-name binding as a fallback.` |
| `src/shared/python/contracts.py:294` | `# Fallback: bind the decorated function's args, then select only the` |
| `src/shared/python/core/_core.py:87` | `# Fallback when running in a minimal environment without the full package` |
| `src/shared/python/core/numerical_constants.py:27` | `"""Finite difference step size for Jacobian derivative approximation [dimensionless].` |
| `src/shared/python/core/numerical_constants.py:183` | `"""Condition number threshold for automatic pseudoinverse fallback [dimensionless].` |
| `src/shared/python/core/physics_constants.py:90` | `"Solid sphere approximation",` |
| `src/shared/python/core/physics_constants.py:238` | `# of two independently-drifting literals. Treat as a placeholder pending a` |
| `src/shared/python/dashboard/advanced_analysis.py:211` | `dim_idx = 0  # Fallback to first dimension if invalid` |
| `src/shared/python/dashboard/widgets.py:346` | `# Fallback to generic indices` |
| `src/shared/python/dashboard/widgets.py:571` | `data = np.zeros((len(data), 1))  # Invalid index fallback` |
| `src/shared/python/dashboard/widgets.py:858` | `# Fallback: Scrape metric options?` |
| `src/shared/python/data_io/_path_utils.py:28` | `The previous heuristic accepted any ancestor containing a directory named` |
| `src/shared/python/data_io/common_utils.py:288` | `# Fallback: traverse up until we find 'shared' or root` |
| `src/shared/python/data_io/export.py:445` | `"""Placeholder hook for simulation recording exports (#15014).` |
| `src/shared/python/data_io/export.py:459` | `"export_to_c3d is a placeholder and does not write C3D marker data. "` |
| `src/shared/python/data_io/export.py:673` | `"Placeholder only — use motion_capture.canonical_c3d_exporter "` |
| `src/shared/python/data_io/path_utils.py:56` | `# Fallback: assume standard structure` |
| `src/shared/python/data_io/path_utils.py:59` | `f"Could not find .git, using fallback: {_path_cache['repo_root']}"` |
| `src/shared/python/data_io/user_config_root.py:69` | `# Graceful fallback if platformdirs is somehow unavailable at runtime` |
| `src/shared/python/data_processor/__init__.py:8` | `Phase 2: engine contract definition and Python wrapper with pandas fallback.` |
| `src/shared/python/data_processor/rust_engine.py:20` | `- ''cancel()'' — signal cancellation (no-op for pandas fallback)` |
| `src/shared/python/data_processor/rust_engine.py:53` | `"data_processor_core native extension not found; using pandas fallback"` |
| `src/shared/python/data_processor/rust_engine.py:90` | `The pandas fallback checks this flag at batch boundaries.  The native Rust` |
| `src/shared/python/data_processor/rust_engine.py:176` | `# ── pandas fallback ──────────────────────────────────────────────────────` |
| `src/shared/python/data_processor/rust_engine.py:233` | `# ── pandas fallback ──────────────────────────────────────────────────────` |
| `src/shared/python/data_processor/rust_engine.py:276` | `# ── pandas fallback ──────────────────────────────────────────────────────` |
| `src/shared/python/data_processor/rust_engine.py:329` | `# the pandas fallback so CI can run contract tests without Phase 3.` |
| `src/shared/python/data_processor/rust_engine.py:338` | `# ── pandas fallback ──────────────────────────────────────────────────────` |
| `src/shared/python/data_processor/rust_engine.py:404` | `# ── pandas fallback ──────────────────────────────────────────────────────` |
| `src/shared/python/docker_config.py:18` | `# Legacy images for fallback/cleanup validation` |
| `src/shared/python/engine_core/canonical_state_io.py:35` | `"""Backend placeholder; ''to_canonical_v2'' / ''from_canonical_v2'' do not call it."""` |
| `src/shared/python/engine_core/capabilities.py:80` | `PARTIAL: Working but incomplete (e.g., placeholder contact forces)` |
| `src/shared/python/engine_core/unified_engine_interface.py:391` | `logger.warning(f"Failed to load {engine_type}, trying MuJoCo as fallback")` |
| `src/shared/python/estimation/dime_dynamics_window.py:497` | `represented by a placeholder residual; callers must handle this error.` |
| `src/shared/python/estimation/dime_learned_initializers.py:508` | `# Fallback to first valid episode` |
| `src/shared/python/estimation/dime_learned_initializers.py:583` | `"""Adaptive initializer combining learned proposals and classical fallback."""` |
| `src/shared/python/estimation/dime_learned_initializers.py:605` | `logger.info("Learned proposal unavailable, classical fallback: %s", err)` |
| `src/shared/python/estimation/dime_learned_initializers.py:632` | `metadata={"fallback_reason": f"OOD fallback: {str(err)}"},` |
| `src/shared/python/estimation/dime_observation_factors.py:140` | `- pseudo_huber: smooth differentiable approximation to Huber.` |
| `src/shared/python/estimation/fit_uncertainty.py:1` | `"""Least-squares parameter uncertainty via Gauss-Newton / Laplace approximation (#11021).` |
| `src/shared/python/estimation/fit_uncertainty.py:28` | `"""Laplace approximation of parameter uncertainty for least-squares fits.` |
| `src/shared/python/estimation/fit_uncertainty.py:161` | `"""Compute parameter covariance via Gauss-Newton / Laplace approximation.` |
| `src/shared/python/estimation/mosaic/analytic_derivatives.py:7` | `- Fallback to high-order finite differences if a physics engine lacks analytic derivatives.` |
| `src/shared/python/estimation/mosaic/analytic_derivatives.py:275` | `# Numerical fallback for engines lacking analytic derivatives` |
| `src/shared/python/estimation/mosaic/analytic_derivatives.py:287` | `"""High-order central finite difference fallback."""` |
| `src/shared/python/estimation/mosaic/benchmark_protocol.py:155` | `# Fallback to repo root if path is relative and called from subfolder` |
| `src/shared/python/force_overlay/renderers/opencv_segments.py:150` | `# Procedural capsule fallback` |
| `src/shared/python/golf_simulator/packaging.py:53` | `msgs.append(f"Optional package '{pkg}' is absent (fallback available).")` |
| `src/shared/python/golf_viz/_colors.py:140` | `fallback = ROLL_MODE_RGBA["stopped"]` |
| `src/shared/python/golf_viz/_colors.py:143` | `out[i] = ROLL_MODE_RGBA.get(name, fallback)` |
| `src/shared/python/grip_contact/batched_pair_contact.py:200` | `"""''diff / dist'', or the reference's deterministic fallback if coincident."""` |
| `src/shared/python/grip_contact/friction_band.py:3` | `Replaces placeholder ContactMaterial friction with a cited friction band` |
| `src/shared/python/grip_contact/pair_contact.py:693` | `def _unit3(v: Sequence[float], fallback: Sequence[float]) -> Vec3:` |
| `src/shared/python/grip_contact/pair_contact.py:697` | `return (fallback[0], fallback[1], fallback[2])` |
| `src/shared/python/grip_contact/parameters.py:151` | `status: str = "placeholder (phase 2)"` |
| `src/shared/python/grip_contact/parameters.py:152` | `source: str = "placeholder (phase 2)"` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:14` | `Fallback` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:17` | `:class:'NullToolsSidebar' placeholder so that Sidekick design tokens are` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:37` | `"""Minimal in-repo placeholder for the optional Tools sidebar.` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:92` | `"""No-op: this placeholder is its own widget."""` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:149` | `default), a :class:'NullToolsSidebar' placeholder is docked instead so` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:158` | `absent, install a :class:'NullToolsSidebar' placeholder.  Pass` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:202` | `"""Install a :class:'NullToolsSidebar' placeholder into *main_window*.` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:218` | `# installed=True so callers know the fallback path was reached.` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:223` | `reason="null sidebar fallback installed (Tools repo not available)",` |
| `src/shared/python/gui_pkg/help_system.py:58` | `# ''user_manual.md'' is a 124-line index kept as a fallback. F1 pointed at the` |
| `src/shared/python/gui_pkg/help_system.py:101` | `The markdown content for the topic, or a fallback message.` |
| `src/shared/python/gui_pkg/help_system.py:134` | `# Fallback: try to extract section from USER_MANUAL_PATH` |
| `src/shared/python/gui_pkg/video_pose_pipeline.py:160` | `# Fallback to frame-by-frame processing` |
| `src/shared/python/gui_pkg/video_pose_pipeline.py:312` | `"""Process video frame by frame (fallback method)."""` |
| `src/shared/python/gui_pkg/viewpoint_controls.py:376` | `# Default fallback` |
| `src/shared/python/hand_load_nullspace/simulation_output.py:7` | `infinite values and placeholder zero-fills are refused.` |
| `src/shared/python/humanoid_character_builder/core/anthropometry.py:199` | `#: Placeholder CM and radii of the virtual segments (not de Leva values).` |
| `src/shared/python/humanoid_character_builder/core/body_parameters.py:244` | `# heuristic anthropometric mapping. None preserves legacy behavior.` |
| `src/shared/python/humanoid_character_builder/core/model.py:250` | `# Heuristic: links containing "foot" in name` |
| `src/shared/python/humanoid_character_builder/core/model.py:256` | `# Fallback: find lowest links` |
| `src/shared/python/humanoid_character_builder/core/segment_definitions.py:30` | `GIMBAL = "gimbal"  # 3 DOF (ball joint approximation)` |
| `src/shared/python/humanoid_character_builder/generators/_mesh_makehuman.py:48` | `This is a placeholder for future MakeHuman integration.` |
| `src/shared/python/humanoid_character_builder/generators/_mesh_smplx.py:302` | `over the heuristic mapping below (#8404). ''BodyParameters'' already` |
| `src/shared/python/humanoid_character_builder/generators/_mesh_smplx.py:550` | `# Fallback: use approximate vertex ranges` |
| `src/shared/python/humanoid_character_builder/generators/_mesh_smplx.py:625` | `"""Fallback segmentation using z-coordinate slicing."""` |
| `src/shared/python/humanoid_character_builder/generators/_primitive_generator.py:27` | `This is the fallback generator that creates simple geometric shapes` |
| `src/shared/python/humanoid_character_builder/generators/_smplx_generator.py:9` | `to ''_mesh_smplx''. The copy's silent fallback to primitive meshes on failure` |
| `src/shared/python/humanoid_character_builder/generators/mesh_generator_factory.py:101` | `# Final fallback` |
| `src/shared/python/humanoid_character_builder/generators/mesh_generator_primitive.py:121` | `This is the fallback generator that creates simple geometric shapes` |
| `src/shared/python/humanoid_character_builder/generators/mesh_generator_smplx.py:122` | `This is a placeholder for future SMPL-X integration.` |
| `src/shared/python/humanoid_character_builder/generators/mesh_generator_smplx.py:238` | `# Fallback to primitive generator` |
| `src/shared/python/humanoid_character_builder/generators/mesh_generator_smplx.py:436` | `"""Fallback segmentation using z-coordinate slicing."""` |
| `src/shared/python/humanoid_character_builder/interfaces/api.py:493` | `# Primitive approximation` |
| `src/shared/python/humanoid_character_builder/mesh/_cg_decimation.py:21` | `# same notion of "decimation" used by the existing VHACD fallback).` |
| `src/shared/python/humanoid_character_builder/mesh/_cg_decimation.py:43` | `# Heuristic: pick a voxel resolution targeting roughly the requested` |
| `src/shared/python/humanoid_character_builder/mesh/collision_generator.py:104` | `logger.warning("VHACD not available - using fallback decomposition")` |
| `src/shared/python/humanoid_character_builder/mesh/collision_generator.py:333` | `# Fallback to pybullet VHACD` |
| `src/shared/python/humanoid_character_builder/mesh/collision_generator.py:449` | `# Fallback to vertex clustering` |
| `src/shared/python/humanoid_character_builder/mesh/inertia_calculator.py:44` | `# Use primitive shape approximation (box, cylinder, etc.)` |
| `src/shared/python/humanoid_character_builder/mesh/inertia_calculator.py:150` | `"""Create default inertia (small sphere approximation)."""` |
| `src/shared/python/humanoid_character_builder/mesh/mesh_processor.py:362` | `logger.debug("quadric_decimation unavailable, trying fallback: %s", e)` |
| `src/shared/python/humanoid_character_builder/mesh/mesh_processor.py:364` | `# Fallback: vertex clustering` |
| `src/shared/python/humanoid_character_builder/mesh/primitive_inertia.py:5` | `(box, cylinder, sphere, capsule) as a fallback when mesh-based` |
| `src/shared/python/humanoid_character_builder/mesh/primitive_inertia.py:44` | `useful as a fallback when meshes are unavailable or for` |
| `src/shared/python/humanoid_character_builder/mesh/primitive_inertia.py:372` | `# Default fallback` |
| `src/shared/python/humanoid_character_builder/tests/test_collision_geometry.py:43` | `# Even if fallback, it should produce a valid mesh` |
| `src/shared/python/humanoid_character_builder/tests/test_physics_validator.py:39` | `# Default inertia is valid (sphere approximation)` |
| `src/shared/python/impact_optimization/kinematic_binding.py:172` | `"assumed placeholder, not a cited value, so the rung says nothing "` |
| `src/shared/python/impact_optimization/shot_presets.py:29` | `#: approximation for a driver); the rest comes from the path.` |
| `src/shared/python/impact_optimization/shot_presets.py:42` | `_W_ASSUME = "start line = 0.75*face + 0.25*path (D-plane approximation, unsourced)"` |
| `src/shared/python/impact_optimization/speed_continuation.py:217` | `"limit is an assumed placeholder, not a cited value, so the "` |
| `src/shared/python/impact_parameters/conditions.py:108` | `should pass ''contact_index'' (or ''impact_index''): the peak-speed fallback` |
| `src/shared/python/injury/__init__.py:11` | `- InjuryRiskScorer: Aggregate screening scores (heuristic bands, not clinical limits)` |
| `src/shared/python/injury/heuristic_disclaimers.py:7` | `heuristic pathway.` |
| `src/shared/python/injury/heuristic_disclaimers.py:16` | `"Heuristic closed-form estimate using a fixed 5 cm moment arm and lumbar "` |
| `src/shared/python/injury/injury_risk.py:9` | `are heuristic defaults for relative comparison, not validated clinical thresholds.` |
| `src/shared/python/injury/injury_risk.py:195` | `description="Heuristic axial compression screening (not clinical limit)",` |
| `src/shared/python/injury/injury_risk.py:209` | `description="Heuristic lateral shear screening (not clinical limit)",` |
| `src/shared/python/injury/injury_risk.py:357` | `description="Backswing:downswing tempo ratio (coaching heuristic)",` |
| `src/shared/python/injury/injury_risk.py:554` | `"Heuristic composite score is elevated relative to internal bands. "` |
| `src/shared/python/injury/joint_stress.py:91` | `Fixing the sign does not validate the injury heuristic: the risk thresholds` |
| `src/shared/python/injury/joint_stress.py:535` | `Fixing the sign does not validate the injury heuristic. The thresholds` |
| `src/shared/python/injury/spinal_load_analysis.py:8` | `Heuristic screening estimates for lumbar loading during the golf swing. Default` |
| `src/shared/python/injury/spinal_load_analysis.py:11` | `without applying these heuristic screening bands.` |
| `src/shared/python/injury/spinal_load_analysis.py:66` | `NOT_ASSESSED = "not_assessed"  # heuristic bands do not apply (model loads)` |
| `src/shared/python/injury/spinal_load_analysis.py:142` | `# Load provenance (SPN-12). Heuristic risk bands are valid for the` |
| `src/shared/python/injury/spinal_load_analysis.py:143` | `# heuristic provider only and are not applied to model-based loads.` |
| `src/shared/python/injury/spinal_load_analysis.py:148` | `# Limits of the heuristic pathway; empty when unset (model loads set separately).` |
| `src/shared/python/injury/spinal_load_analysis.py:154` | `return "Model-based spinal loads (see provider provenance; not heuristic)"` |
| `src/shared/python/injury/spinal_load_analysis.py:155` | `return "Heuristic spinal load estimate (not inverse dynamics)"` |
| `src/shared/python/injury/spinal_load_analysis.py:179` | `Heuristic lumbar load screening for the golf swing.` |
| `src/shared/python/injury/spinal_load_analysis.py:203` | `# Internal screening bands (heuristic defaults, not clinical thresholds)` |
| `src/shared/python/injury/spinal_load_analysis.py:236` | `provider: Source of per-level loads (default: the heuristic provider,` |
| `src/shared/python/injury/spinal_load_analysis.py:238` | `provider replaces the heuristic loads and skips the heuristic` |
| `src/shared/python/injury/spinal_load_analysis.py:302` | `else "Model-based spinal loads; heuristic screening bands not applied.",` |
| `src/shared/python/injury/spinal_load_analysis.py:327` | `# only decides whether the heuristic risk bands apply (below).` |
| `src/shared/python/injury/spinal_load_analysis.py:345` | `# Assess risk levels (heuristic bands: heuristic loads only)` |
| `src/shared/python/injury/spinal_load_analysis.py:588` | `"""Map peak heuristic loads to internal screening bands (not clinical limits)."""` |
| `src/shared/python/injury/spinal_load_analysis.py:702` | `"Heuristic screening bands are in the low internal range for this "` |
| `src/shared/python/injury/spinal_load_providers.py:1` | `"""Spinal load providers: heuristic and model-based behind one interface (SPN-12).` |
| `src/shared/python/injury/spinal_load_providers.py:4` | `heuristic (body-weight share above the level, torque over a fixed 5 cm moment` |
| `src/shared/python/injury/spinal_load_providers.py:8` | `* :class:'HeuristicSpinalLoadProvider' wraps the unchanged heuristic and labels` |
| `src/shared/python/injury/spinal_load_providers.py:9` | `every output ''heuristic'' (provenance ''solver'', ''distribution_source''` |
| `src/shared/python/injury/spinal_load_providers.py:10` | `and ''provider_label''), so a heuristic series cannot be mistaken for a model` |
| `src/shared/python/injury/spinal_load_providers.py:19` | `ML shear ''+F_z''. The heuristic risk thresholds apply to heuristic output` |
| `src/shared/python/injury/spinal_load_providers.py:46` | `#: Identifier of the heuristic provider; also surfaced by the analyzer result.` |
| `src/shared/python/injury/spinal_load_providers.py:79` | `provenance = dict.fromkeys(REQUIRED_PROVENANCE_KEYS, "n/a (heuristic)")` |
| `src/shared/python/injury/spinal_load_providers.py:83` | `"heuristic closed-form estimate, not a distributed model load"` |
| `src/shared/python/injury/spinal_load_providers.py:85` | `provenance["external_loads"] = "not modelled (heuristic)"` |
| `src/shared/python/injury/spinal_load_providers.py:86` | `provenance["provider_label"] = "heuristic"` |
| `src/shared/python/injury/spinal_load_providers.py:91` | `"""The legacy analyzer heuristic exposed as a labelled load series.` |
| `src/shared/python/injury/spinal_load_providers.py:119` | `"""Return the heuristic loads as a series labelled ''heuristic''."""` |
| `src/shared/python/injury/spinal_load_providers.py:171` | `raise ValueError("provider_id must not reuse the heuristic provider id")` |
| `src/shared/python/loop_nullspace/functional_identifiability.py:43` | `**declared polygonal approximation** of any friction cone.  An *outer*` |
| `src/shared/python/loop_nullspace/functional_identifiability.py:44` | `approximation therefore yields certified outer bounds on the exact cone set;` |
| `src/shared/python/loop_nullspace/functional_identifiability.py:45` | `an *inner* approximation yields inner bounds only.  No exact second-order-cone` |
| `src/shared/python/loop_nullspace/functional_identifiability.py:324` | `extrema over the declared polygonal cone approximation; outer` |
| `src/shared/python/loop_nullspace/minimum_intervention.py:24` | `an identity, not an approximation.` |
| `src/shared/python/loop_nullspace/qp_core.py:12` | `There is no fallback to another optimizer, because that would change the` |
| `src/shared/python/loop_nullspace/solvers.py:11` | `* There is never a silent fallback.  A missing backend raises ''ImportError''` |
| `src/shared/python/loop_nullspace/torque_limits.py:7` | `default in ''control_interface'' is a placeholder and is refused here.` |
| `src/shared/python/loop_nullspace/torque_limits.py:28` | `PLACEHOLDER_SOURCES = frozenset({"control_interface", "placeholder"})` |
| `src/shared/python/loop_nullspace/torque_limits.py:37` | `tau_hi'', no placeholder source, no uniform constant limit.` |
| `src/shared/python/loop_nullspace/torque_limits.py:51` | `f"source {self.source_id!r} is a placeholder, not a torque capacity"` |
| `src/shared/python/loop_nullspace/torque_limits.py:65` | `f"uniform torque limit {both[0]:g} N m is a placeholder, refused"` |
| `src/shared/python/model_appearance/body_skin_export.py:184` | `The loft fallback is deprecated (''golfer_model_versions''); using it logs` |
| `src/shared/python/model_appearance/canonical_golfer_gate.py:99` | `"fallback (#15684)",` |
| `src/shared/python/model_appearance/club_head_mesh.py:266` | `"""The head for a club alias or library name, Tools first, STL fallback.` |
| `src/shared/python/model_appearance/geometry.py:113` | `Unlike ''_frame'' there is no silent fallback: a width axis within` |
| `src/shared/python/model_appearance/golfer_model_versions.py:86` | `only the ballpark fallback) or an empty flex rating.` |
| `src/shared/python/model_appearance/hand_backends/procedural_loft.py:60` | `fallback = (` |
| `src/shared/python/model_appearance/hand_backends/procedural_loft.py:65` | `w0 = fallback - float(np.dot(fallback, tangents[0])) * tangents[0]` |
| `src/shared/python/model_appearance/hand_backends/shadow_skin.py:50` | `def _unit(vec: Array, fallback: Array / None = None) -> Array:` |
| `src/shared/python/model_appearance/hand_backends/shadow_skin.py:51` | `"""Return ''vec'' scaled to unit length, or ''fallback''."""` |
| `src/shared/python/model_appearance/hand_backends/shadow_skin.py:55` | `if fallback is not None:` |
| `src/shared/python/model_appearance/hand_backends/shadow_skin.py:56` | `return _unit(fallback)` |
| `src/shared/python/model_appearance/hand_spec.py:81` | `#: deprecated fallback for unrevised specs (''golfer_model_versions'', #15648).` |
| `src/shared/python/model_generation/builders/urdf_writer.py:296` | `# URDF doesn't have capsule, use cylinder approximation. Warn:` |
| `src/shared/python/model_generation/converters/mjcf_converter.py:51` | `JointType.PLANAR: "slide",  # Approximation` |
| `src/shared/python/model_generation/converters/mjcf_converter.py:58` | `"ball": JointType.GIMBAL,  # Approximation` |
| `src/shared/python/model_generation/converters/mjcf_converter.py:329` | `except Exception as exc:  # pragma: no cover - fallback path` |
| `src/shared/python/model_generation/converters/simscape/simscape_converter.py:136` | `SimscapeBlockType.SPHERICAL_JOINT: JointType.GIMBAL,  # Approximation` |
| `src/shared/python/model_generation/converters/simscape/simscape_converter.py:138` | `SimscapeBlockType.CYLINDRICAL_JOINT: JointType.REVOLUTE,  # Approximation` |
| `src/shared/python/model_generation/converters/urdf_parser.py:289` | `except Exception as exc:  # pragma: no cover - fallback path` |
| `src/shared/python/model_generation/core/constants.py:16` | `# Fallback for environments where utils is not on PYTHONPATH` |
| `src/shared/python/model_generation/core/physics_validation.py:396` | `# Simplified: use bounding sphere approximation` |
| `src/shared/python/model_generation/core/types.py:47` | `GIMBAL = "gimbal"  # 3-DOF (spherical approximation)` |
| `src/shared/python/model_generation/editor/_text_editor_validation.py:374` | `# This is a simple heuristic - search for element in content` |
| `src/shared/python/model_generation/editor/text_editor_validation_mixin.py:386` | `# This is a simple heuristic - search for element in content` |
| `src/shared/python/model_generation/inertia/__init__.py:6` | `- Primitive approximation (analytical formulas)` |
| `src/shared/python/model_generation/inertia/calculator.py:336` | `"""Create a default inertia result for fallback cases."""` |
| `src/shared/python/model_generation/inertia/result.py:136` | `"""Create default inertia with small sphere approximation (0.1 * mass)."""` |
| `src/shared/python/model_generation/tests/test_urdf_roundtrip.py:285` | `outside_mesh.write_text("placeholder")` |
| `src/shared/python/motion_matching/anatomical_meshes.py:7` | `with documented graceful fallback to primitive visuals when permitted.` |
| `src/shared/python/motion_matching/anatomical_meshes.py:360` | `to primitive visual shapes while recording the fallback status.` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:4` | `independently admitted fallback. A solver result is only a proposal: this loop` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:49` | `fallback = np.asarray(self.fallback_plan, dtype=np.float64)` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:55` | `or fallback.shape != initial.shape` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:58` | `or not all(np.isfinite(a).all() for a in (initial, fallback, lower, upper))` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:62` | `or np.any(fallback < lower)` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:63` | `or np.any(fallback > upper)` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:71` | `("fallback_plan", fallback),` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:191` | `"fallback evaluation requires finite cost and margins"` |
| `src/shared/python/motion_matching/bounded_nmpc.py:1` | `"""Optional bounded shooting NMPC with a verified actuator fallback (F05).` |
| `src/shared/python/motion_matching/bounded_nmpc.py:175` | `fallback: Array` |
| `src/shared/python/motion_matching/bounded_nmpc.py:187` | `object.__setattr__(self, "fallback", _frozen(self.fallback))` |
| `src/shared/python/motion_matching/bounded_nmpc.py:191` | `"""Warm-started robust direct-shooting MPC with one safe fallback path."""` |
| `src/shared/python/motion_matching/bounded_nmpc.py:197` | `fallback: FallbackFunction,` |
| `src/shared/python/motion_matching/bounded_nmpc.py:203` | `if not callable(fallback) or not callable(clock):` |
| `src/shared/python/motion_matching/bounded_nmpc.py:204` | `raise ValueError("fallback and monotonic clock must be callable")` |
| `src/shared/python/motion_matching/bounded_nmpc.py:207` | `self.fallback = fallback` |
| `src/shared/python/motion_matching/bounded_nmpc.py:269` | `command = np.asarray(self.fallback(state.copy(), time_s), dtype=float)` |
| `src/shared/python/motion_matching/bounded_nmpc.py:271` | `raise ValueError("fallback command has invalid actuator shape or values")` |
| `src/shared/python/motion_matching/bounded_nmpc.py:274` | `raise ValueError("fallback violates actuator bounds or slew policy")` |
| `src/shared/python/motion_matching/bounded_nmpc.py:281` | `raise ValueError("fallback violates next-state bounds")` |
| `src/shared/python/motion_matching/bounded_nmpc.py:372` | `fallback=safe,` |
| `src/shared/python/motion_matching/club_ball_target.py:214` | `* ''spin_rpm'' := ''NaN'' (no acceptable approximation from club state).` |
| `src/shared/python/motion_matching/club_only/constrained_ik.py:3` | `Native Pink versus DLS fallback capabilities are recorded distinctly;` |
| `src/shared/python/motion_matching/club_only/ui_integration.py:507` | `"observation is required; silent fixture fallback is prohibited"` |
| `src/shared/python/motion_matching/club_only/workbook_identity.py:430` | `repository, so there is no repo-relative fallback.` |
| `src/shared/python/motion_matching/counterfactual.py:302` | `"""The dynamics a rollout integrates (no placeholder inertia exists).` |
| `src/shared/python/motion_matching/counterfactual.py:588` | `call raises ''ValueError'' naming the input (no placeholder inertia).` |
| `src/shared/python/motion_matching/counterfactual_provider.py:9` | `with a message naming the missing input.  No placeholder inertia exists.` |
| `src/shared/python/motion_matching/engine_init_profiler.py:302` | `memory_delta_mb=0.0,  # Placeholder` |
| `src/shared/python/motion_matching/equality_least_squares.py:182` | `"message": "Physical residual evaluation budget exhausted; returned evaluated fallback",` |
| `src/shared/python/motion_matching/evidence_integrity.py:22` | `"""Return True when ''value'' is a 64-hex-digit digest, not the all-zero placeholder."""` |
| `src/shared/python/motion_matching/evidence_integrity.py:41` | `# a present placeholder is refused.` |
| `src/shared/python/motion_matching/evidence_integrity.py:51` | `reason="" if valid else "placeholder capture hash",` |
| `src/shared/python/motion_matching/evidence_validator.py:393` | `f"path heuristic lane={lane!r}"` |
| `src/shared/python/motion_matching/evidence_validator.py:406` | `f"path heuristic engine={engine!r}"` |
| `src/shared/python/motion_matching/evidence_validator.py:419` | `f"path heuristic capture={capture!r}"` |
| `src/shared/python/motion_matching/execution/spec_builder.py:1100` | `"chain shaft (#15684); rigid is a ballpark fallback only"` |
| `src/shared/python/motion_matching/execution/spec_revisions.py:10` | `the registry's flex. A rigid club is only the explicit ballpark fallback` |
| `src/shared/python/motion_matching/execution/spec_revisions.py:61` | `fallback for a quick first match and logs a warning.` |
| `src/shared/python/motion_matching/execution/spec_revisions.py:73` | `"Rigid club: ballpark fallback only; the current golfer model %s "` |
| `src/shared/python/motion_matching/execution/spec_revisions.py:136` | `fallback). ''handedness="left"'' then mirrors the result through the` |
| `src/shared/python/motion_matching/force_nullspace/redistribution.py:7` | `''ImportError'' naming the ''loop-nullspace'' extra; there is no fallback.` |
| `src/shared/python/motion_matching/full_body_forward_dynamics.py:360` | `"""Construct a fallback ForwardRolloutResult when numerical integration fails or is invalid."""` |
| `src/shared/python/motion_matching/grip_contract.py:83` | `#: (an approximation that varies with hand size, not a measurement).` |
| `src/shared/python/motion_matching/hip_calibration.py:336` | `markers give the ankle-fallback flexion plane (:func:'knee_flexion_axis').` |
| `src/shared/python/motion_matching/historical_fit/solver.py:369` | `"""Compose optional point derivatives, preserving legacy closure fallback."""` |
| `src/shared/python/motion_matching/hybrid.py:450` | `# NM-08: verified inference with safe classical fallback` |
| `src/shared/python/motion_matching/hybrid.py:472` | `"""Orchestrate verified inference with safe classical fallback (NM-08)."""` |
| `src/shared/python/motion_matching/inverse/ood_rejection.py:123` | `fallback: str / None = None` |
| `src/shared/python/motion_matching/inverse/ood_rejection.py:132` | `_check(self.fallback == "classical_initializer", "bad fallback")` |
| `src/shared/python/motion_matching/inverse/ood_rejection.py:138` | `_check(self.fallback is None and self.ood_reason is None, "unexpected fallback")` |
| `src/shared/python/motion_matching/inverse/regressor_training.py:520` | `"""Fallback parquet loader matching ''COMPACT_DATASET_SCHEMA.md''."""` |
| `src/shared/python/motion_matching/inverse/training.py:554` | `"""Fallback parquet loader matching ''COMPACT_DATASET_SCHEMA.md''."""` |
| `src/shared/python/motion_matching/kinematic_smoothing.py:151` | `# Fallback if scipy signal raises or is unavailable` |
| `src/shared/python/motion_matching/kinematic_smoothing.py:280` | `# Heuristic score: lower RMSE is better, penalized if jerk exceeds limit` |
| `src/shared/python/motion_matching/ledger_schema.py:118` | `description="Diagnostic classification reason or fallback note",` |
| `src/shared/python/motion_matching/legacy_spec_migration.py:200` | `"""Upgrade a right-handed legacy spec to canonical-v2 pins or return fallback."""` |
| `src/shared/python/motion_matching/legacy_spec_migration.py:209` | `msg = "left-handed legacy spec uses deprecated fallback to avoid corrupting wrist geometry"` |
| `src/shared/python/motion_matching/legacy_spec_migration.py:243` | `"""Load one spec JSON file and run migration, returning fallback on errors."""` |
| `src/shared/python/motion_matching/load_club_target.py:15` | `heuristic.` |
| `src/shared/python/motion_matching/loaders/body_json.py:76` | `raise ValueError(f"{path}: all-zero placeholder sha256 digest is prohibited")` |
| `src/shared/python/motion_matching/loaders/c3d.py:5` | `Marker-name discovery is heuristic because the cluster-marker set is not` |
| `src/shared/python/motion_matching/loaders/c3d.py:116` | `heuristic; when ''None'', the loader falls back to` |
| `src/shared/python/motion_matching/loaders/c3d.py:130` | `# whose marker set we can't classify. Only raise when no fallback` |
| `src/shared/python/motion_matching/loaders/c3d.py:309` | `labels. When ''event_label'' is ''None'' the kinematic-peak heuristic is` |
| `src/shared/python/motion_matching/loaders/c3d.py:343` | `"impact heuristic",` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:88` | `# Wrist-marker candidates used by the kinematic-peak heuristic when no` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:209` | `Heuristic: among ''_WRIST_HEURISTIC_MARKERS'' present in the data, choose` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:249` | `absent. Logs at INFO level when no events are present and the heuristic` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:256` | `"kinematic-peak heuristic for impact alignment",` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:373` | `a kinematic-peak heuristic on the wrist marker with the largest finite` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:393` | `of the wrist-speed kinematic-peak heuristic. When` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:396` | `available labels. When ''None'', the heuristic is` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:397` | `used and a fallback INFO log is emitted for files` |
| `src/shared/python/motion_matching/loaders/c3d_body.py:406` | `absent from the C3D file, if the wrist heuristic` |
| `src/shared/python/motion_matching/loaders/matlab_dataset.py:31` | `peak-speed heuristic.` |
| `src/shared/python/motion_matching/loaders/matlab_dataset.py:146` | `# Fallback path: try the integer field. We only accept it when it is a` |
| `src/shared/python/motion_matching/matching_strategy.py:670` | `# Fallback to dynamic spec checks` |
| `src/shared/python/motion_matching/multi_shooting_fit.py:179` | `theta_uncertainty is the Laplace approximation of the fitted objective for theta,` |
| `src/shared/python/motion_matching/pipeline/cli.py:402` | `"--no-neural-fallback",` |
| `src/shared/python/motion_matching/pipeline/cli.py:404` | `help="disable classical fallback when neural proposal is rejected or unavailable",` |
| `src/shared/python/motion_matching/pipeline/constants.py:65` | `silent fallback to a default rate.` |
| `src/shared/python/motion_matching/pipeline/plants/opensim.py:4` | `Metadata-only construction cannot supply placeholder geometry or dynamics.` |
| `src/shared/python/motion_matching/pipeline/plants/opensim.py:175` | `"Use the independent native replay provider; no placeholder step"` |
| `src/shared/python/motion_matching/pipeline/trajectory_optimiser.py:96` | `injected proposal or falls back to classical start (unless fallback disabled).` |
| `src/shared/python/motion_matching/prefix_fit.py:291` | `parameter_uncertainty is the Laplace approximation of the fitted objective,` |
| `src/shared/python/motion_matching/prefix_fit.py:596` | `None preserves SciPy's default. At zero SciPy uses its default fallback.` |
| `src/shared/python/motion_matching/provider.py:172` | `attribute (with a ''try/except ImportError'' fallback so the` |
| `src/shared/python/motion_matching/segment_scaling.py:8` | `approximation that the provenance records). The result is a new document` |
| `src/shared/python/motion_matching/surrogate/compact/training.py:264` | `trials_df = trials_df.collect().to_pandas()  # polars LazyFrame fallback` |
| `src/shared/python/motion_matching/surrogate/compact/training.py:322` | `# Fallback: direct parquet read.` |
| `src/shared/python/motion_matching/visualization/simulation_viewer.py:255` | `# MuJoCo renderer fallback / desktop preview` |
| `src/shared/python/motion_pipeline/ik/base.py:30` | `GEOMETRIC = "geometric"  # Fallback geometric solver` |
| `src/shared/python/motion_pipeline/ik/geometric_backend.py:9` | `available, so it serves as the canonical fallback solver and the reference` |
| `src/shared/python/motion_pipeline/ik/opensim_backend.py:33` | `geometric fallback for headless or hermetic test environments.` |
| `src/shared/python/motion_pipeline/matching/base.py:596` | `allow_experimental: Opt in to unavailable placeholder backends for` |
| `src/shared/python/motion_pipeline/matching/cmc.py:12` | `callback as a placeholder that returns zero torques when OpenSim is` |
| `src/shared/python/motion_pipeline/matching/cmc.py:48` | `except Exception:  # pragma: no cover - fallback path  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/cmc.py:68` | `LP/QP remains a placeholder pending issue #5254 slice 6.` |
| `src/shared/python/motion_pipeline/matching/cmc.py:200` | `# Lazily attempt to load OpenSim so the placeholder path still` |
| `src/shared/python/motion_pipeline/matching/cmc.py:221` | `Exception  # noqa: BLE001 - safety fallback to pure-Python CMC` |
| `src/shared/python/motion_pipeline/matching/cmc.py:222` | `) as exc:  # pragma: no cover - safety fallback` |
| `src/shared/python/motion_pipeline/matching/cmc.py:256` | `# placeholder (issue #5269 -> #5254 slice 6). The outer-loop` |
| `src/shared/python/motion_pipeline/matching/cmc.py:266` | `message="CMC solver - placeholder torques (full CMC not yet implemented)",` |
| `src/shared/python/motion_pipeline/matching/contact.py:154` | `Heuristic stance-phase detection from joint kinematics.` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:37` | `except Exception:  # pragma: no cover - fallback path  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:296` | `"""Run the per-frame pin.rnea driver loop (Rust or Python fallback)."""` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:306` | `"upstream_pinocchio_id rust path failed (%s); fallback", exc` |
| `src/shared/python/motion_pipeline/matching/rra.py:56` | `# Placeholder implementation` |
| `src/shared/python/motion_pipeline/matching/rra.py:64` | `# Return placeholder result` |
| `src/shared/python/motion_pipeline/matching/torque_mujoco.py:255` | `# never run on the historical empty ''<mujoco/>'' placeholder.` |
| `src/shared/python/motion_pipeline/matching/torque_mujoco.py:326` | `# torques. The empty-model fallback yields all zeros -> not a real` |
| `src/shared/python/motion_pipeline/preprocessing/_filter_pure_python.py:190` | `# Fallback to simple moving average if scipy not available` |
| `src/shared/python/motion_pipeline/preprocessing/_filter_pure_python.py:215` | `# Fallback to moving average` |
| `src/shared/python/motion_pipeline/preprocessing/_filter_pure_python.py:271` | `# _moving_average is itself the no-SciPy fallback for the other` |
| `src/shared/python/motion_pipeline/preprocessing/_filter_pure_python.py:313` | `"""Exponentially-weighted moving average fallback (no SciPy required)."""` |
| `src/shared/python/motion_pipeline/preprocessing/_gap_fill_pure_python.py:4` | `importable for callers that historically selected the pure-Python fallback` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:10` | `''_filter_pure_python.py'' is used as a transparent fallback. The public API` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:33` | `except ImportError:  # pragma: no cover - fallback path` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:205` | `"""Apply Savitzky-Golay filter (Rust kernel with Python fallback)."""` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:223` | `"""Apply median filter (Rust kernel with Python fallback)."""` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:240` | `"""Apply Gaussian filter (Rust kernel with Python fallback)."""` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:276` | `"""Apply Kalman filter — Rust kernel preferred, pure-Python fallback below."""` |
| `src/shared/python/motion_pipeline/preprocessing/filter.py:362` | `"""Exponentially-weighted moving average fallback (no SciPy required)."""` |
| `src/shared/python/motion_pipeline/preprocessing/gap_fill.py:11` | `preserved as a fallback for environments that do not ship the wheel.` |
| `src/shared/python/motion_pipeline/preprocessing/gap_fill.py:109` | `# fallback for any frames it cannot reconstruct.` |
| `src/shared/python/motion_pipeline/preprocessing/gap_fill.py:349` | `"""Cubic spline interpolation for keypoints (placeholder)."""` |
| `src/shared/python/motion_pipeline/preprocessing/gap_fill.py:359` | `"""Cubic spline interpolation for markers (placeholder)."""` |
| `src/shared/python/motion_pipeline/preprocessing/gap_fill.py:481` | `fallback (issue #8927 is a performance change, not a semantics change),` |
| `src/shared/python/motion_pipeline/preprocessing/gap_fill.py:623` | `# Linear fallback for frames PCA could not handle.` |
| `src/shared/python/motion_pipeline/preprocessing/normalize.py:303` | `# Heuristic: check which axis has the largest variance (typically up)` |
| `src/shared/python/motion_pipeline/preprocessing/normalize.py:342` | `# Heuristic: check typical human height (~1.7m)` |
| `src/shared/python/motion_pipeline/preprocessing/resample.py:8` | `fallback in ''_resample_pure_python.py'' is used otherwise.` |
| `src/shared/python/motion_pipeline/preprocessing/resample.py:50` | `# Pure-Python fallback: vectorized per-axis linear interpolation.` |
| `src/shared/python/motion_pipeline/preprocessing/resample.py:93` | `# Resample each keypoint dimension (Rust kernel or numpy fallback)` |
| `src/shared/python/motion_pipeline/preprocessing/resample.py:127` | `# Resample each marker dimension (Rust kernel or numpy fallback)` |
| `src/shared/python/motion_pipeline/scaling/anthropometric.py:333` | `# Fallback: use any marker` |
| `src/shared/python/motion_pipeline/sources/bvh_adapter.py:7` | `remains the canonical fallback.` |
| `src/shared/python/motion_pipeline/sources/c3d_adapter.py:311` | `# fallback. Consumers requiring proof must confirm units explicitly.` |
| `src/shared/python/motion_pipeline/sources/csv_adapter.py:9` | `heuristic guesses delimiter ('','' or '';'') from the header line.` |
| `src/shared/python/motion_pipeline/sources/hrnet_json_adapter.py:56` | `# Flat form fallback.` |
| `src/shared/python/motion_pipeline/sources/openpose_json_adapter.py:49` | `# Filename heuristic: OpenPose names files <stem>_keypoints.json` |
| `src/shared/python/motion_pipeline/sources/openpose_json_adapter.py:53` | `# Fallback: peek at content` |
| `src/shared/python/motion_pipeline/sources/openpose_json_adapter.py:101` | `# Empty frame -- emit a 1-keypoint zero placeholder so the` |
| `src/shared/python/motion_pipeline/sources/trc_adapter.py:9` | `canonical fallback for clones without the wheel.` |
| `src/shared/python/neural_motion/inference/__init__.py:1` | `"""NM-08: Verified inference orchestration, distribution checks and safe fallback."""` |
| `src/shared/python/neural_motion/inference/orchestration.py:1` | `"""Verified inference orchestration with safe classical fallback (NM-08)."""` |
| `src/shared/python/neural_motion/inference/orchestration.py:59` | `"""Orchestrates neural proposal -> refinement -> acceptance with classical fallback."""` |
| `src/shared/python/neural_motion/turnover/reproduce.py:53` | `f"--neural-model {model_id} --fallback-classical"` |
| `src/shared/python/neural_motion/turnover/reproduce.py:186` | `"""Step 4: Verify observed-motion matching and safe fallback."""` |
| `src/shared/python/optimization/_swing_objectives.py:15` | `#: The spinal compression/shear in ''compute_metrics'' is a heuristic objective` |
| `src/shared/python/optimization/_swing_objectives.py:107` | `''spinal_compression'' / ''spinal_shear'' are heuristic objective terms` |
| `src/shared/python/optimization/backend_registry.py:80` | `solve: Flagship-layout solver, or ''None'' for the scipy fallback` |
| `src/shared/python/optimization/model_provider.py:23` | `- ''"placeholder"'': the bridge's generic ''mass=1.0, I=1e-2'' conditioning` |
| `src/shared/python/optimization/model_provider.py:68` | `InertialSource = Literal["anthropometric", "placeholder"]` |
| `src/shared/python/optimization/model_provider.py:391` | `exposed so the symbolic RNEA can be validated against the placeholder` |
| `src/shared/python/optimization/model_provider.py:408` | `if inertials == "placeholder":` |
| `src/shared/python/optimization/model_provider.py:411` | `f"inertials must be 'anthropometric' or 'placeholder', got {inertials!r}"` |
| `src/shared/python/optimization/model_provider.py:423` | `''inertials'' selects anthropometric (default) or placeholder link` |
| `src/shared/python/optimization/ocp/keypoint_map.py:65` | `"""''keypoint name -> marker name'' for ''schema_name'' (identity fallback)."""` |
| `src/shared/python/optimization/ocp/swing_ocp.py:429` | `fallback = (` |
| `src/shared/python/optimization/ocp/swing_ocp.py:438` | `x_fallback=fallback,` |
| `src/shared/python/optimization/swing_bridge.py:4` | `High-level interface for running a heuristic, gradient-descent-style torque` |
| `src/shared/python/optimization/swing_bridge.py:10` | `3. Runs a fixed-step heuristic refinement of the terminal portion of the` |
| `src/shared/python/pendulum_simulator/cross_engine_perturbation.py:617` | `# 4. Fallback norm of generalized velocities` |
| `src/shared/python/pendulum_simulator/gui/_equations_popup_jacobians_html.py:262` | `<tr><td>Numerical</td><td>Finite-difference approximation: J<sub>ij</sub> ≈` |
| `src/shared/python/pendulum_simulator/gui/analysis_tab.py:52` | `"""Return a placeholder widget when matplotlib is unavailable."""` |
| `src/shared/python/pendulum_simulator/gui/base_pendulum_widget.py:167` | `"""Draw placeholder text when no simulation is loaded."""` |
| `src/shared/python/pendulum_simulator/gui/base_pendulum_widget.py:638` | `window, so no smoothing runs per frame. Fallback (trail populated` |
| `src/shared/python/pendulum_simulator/gui/controls_utils.py:82` | `# ── Full-window dark stylesheet (fallback when fleet ThemeManager unavailable)` |
| `src/shared/python/pendulum_simulator/gui/equations_popup_jacobian_content.py:105` | `<tr><td>Numerical</td><td>Finite-difference approximation: J<sub>ij</sub> ≈` |
| `src/shared/python/pendulum_simulator/gui/golfer_pendulum_widget.py:499` | `# Info and placeholder` |
| `src/shared/python/pendulum_simulator/gui/main_window.py:14` | `- Current dark style preserved as "Pendulum Dark" fallback` |
| `src/shared/python/pendulum_simulator/gui/pendulum_widget.py:199` | `# Fallback: compute the current tip position only` |
| `src/shared/python/pendulum_simulator/gui/pendulum_widget.py:369` | `# Info and placeholder` |
| `src/shared/python/pendulum_simulator/gui/perturbation_panel.py:368` | `# Use a placeholder — caller must wire set_base_coeffs_fn if needed` |
| `src/shared/python/pendulum_simulator/gui/popout_chart.py:13` | `- If matplotlib is unavailable, a graceful fallback message is shown.` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:42` | `logger.debug("pyqtgraph unavailable, using torque plot fallback: %s", exc)` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:158` | `fallback = QLabel(` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:161` | `fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:162` | `fallback.setStyleSheet("color: #808090; font-size: 11px;")` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:163` | `self._outer_layout.addWidget(fallback)` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:271` | `n_joints = 2  # fallback` |
| `src/shared/python/pendulum_simulator/native_backend.py:9` | `pure-Python implementations remain the contract-preserving fallback path.` |
| `src/shared/python/pendulum_simulator/perturbation_analysis.py:86` | `# Use Voss-McCartney approximation: sum of octave bands` |
| `src/shared/python/pendulum_simulator/physics_triple.py:12` | `Segments use the explicitly named point-mass approximation: segment mass is` |
| `src/shared/python/pendulum_simulator/segment_geometry.py:270` | `radius = scale * sqrt(mass / length) â€” heuristic for visual appeal.` |
| `src/shared/python/pendulum_simulator/tolerance_bands.py:3` | `Replaces fixed heuristic tolerances (e.g. 20%) with rigorous bounds derived` |
| `src/shared/python/perturbation/noise.py:54` | `# We use Voss-McCartney approximation: sum of octave bands` |
| `src/shared/python/perturbation/noise.py:76` | `# Fallback for static type analyzers` |
| `src/shared/python/physics/_pre_impact_contracts.py:209` | `Absent is never a zero placeholder.` |
| `src/shared/python/physics/_shaft_model.py:132` | `# Simplified mode shape (polynomial approximation)` |
| `src/shared/python/physics/_terrain_geometry.py:125` | `For simplicity, generates a box approximation. Full mesh` |
| `src/shared/python/physics/_terrain_physics.py:31` | `# These weights are an engineering heuristic (not a measured physical` |
| `src/shared/python/physics/_terrain_physics.py:48` | `# fraction of the spring force; it is a model heuristic, pinned by value tests` |
| `src/shared/python/physics/aerodynamics/_rust_facade.py:1` | `"""Rust-backed aerodynamics facade with pure-Python fallback.` |
| `src/shared/python/physics/aerodynamics/_rust_facade.py:7` | `The pure-Python fallback intentionally re-uses the same` |
| `src/shared/python/physics/aerodynamics/_rust_facade.py:9` | `so behaviour is byte-identical between fallback and reference paths.` |
| `src/shared/python/physics/aerodynamics/_rust_facade.py:152` | `# ── Python fallback ──────────────────────────────────────────────────────────` |
| `src/shared/python/physics/aerodynamics/_rust_facade.py:163` | `''rust_core/upstream-physics/src/aerodynamics.rs'' so the fallback` |
| `src/shared/python/physics/aerodynamics/_rust_facade.py:222` | `fallback. Both paths apply ''spec.wind'' as a relative-velocity` |
| `src/shared/python/physics/ball_enhanced_simulator.py:113` | `Rust facade (:func:'compute_total_force') with pure-Python fallback.` |
| `src/shared/python/physics/ball_flight_validity.py:76` | `Postcondition: an unknown, empty or ''None'' club gets the fallback class` |
| `src/shared/python/physics/ball_flight_validity.py:91` | `''None'' means :func:'launch_spin_envelope' would use the fallback class.` |
| `src/shared/python/physics/ball_simulator.py:10` | `integrator fallback.` |
| `src/shared/python/physics/ball_simulator.py:103` | `Python/Numba fallback).` |
| `src/shared/python/physics/dimple_geometry.py:7` | `The model is intentionally heuristic and is calibrated to industry data` |
| `src/shared/python/physics/dimple_geometry.py:40` | `#: Reference (optimal) values used by the efficiency heuristic.` |
| `src/shared/python/physics/dimple_geometry.py:131` | `# Heuristic factors` |
| `src/shared/python/physics/divot_model.py:33` | `#: ''SurfaceMaterial.hardness'' (heuristic).` |
| `src/shared/python/physics/divot_model.py:43` | `#: spin more than speed (heuristic).` |
| `src/shared/python/physics/energy_monitor.py:141` | `PE = -q.T @ g  # First-order approximation, sufficient for drift monitoring` |
| `src/shared/python/physics/energy_monitor.py:224` | `This is a heuristic estimate. Actual stability depends on system` |
| `src/shared/python/physics/energy_monitor.py:230` | `# Heuristic: For biomechanical systems, estimate based on velocity magnitude` |
| `src/shared/python/physics/energy_monitor.py:245` | `"""Scale velocities to restore energy (variational integrator approximation).` |
| `src/shared/python/physics/energy_monitor.py:247` | `WARNING: This is a heuristic correction, not a rigorous variational integrator.` |
| `src/shared/python/physics/energy_monitor.py:256` | `significant (slow motion), this approximation is poor.` |
| `src/shared/python/physics/energy_monitor.py:276` | `f"⚠️ Energy manifold projection applied (heuristic fix):\\n"` |
| `src/shared/python/physics/ground_reaction_forces.py:70` | `a contact measurement (legacy fallback; not for new features)` |
| `src/shared/python/physics/ground_reaction_forces.py:539` | `"Engine does not support contact force queries; falling back to gravity approximation"` |
| `src/shared/python/physics/ground_reaction_forces.py:547` | `# --- Fallback: static gravity approximation -----------------------` |
| `src/shared/python/physics/ground_reaction_forces.py:548` | `# Known limitation: fallback calculation is inaccurate for dynamic movements.` |
| `src/shared/python/physics/ground_reaction_forces.py:562` | `logger.debug("GRF estimated from gravity approximation (no contact data)")` |
| `src/shared/python/physics/impact_model/models.py:97` | `separate heuristic layer.` |
| `src/shared/python/physics/impact_model/rigid_gear.py:9` | `heuristic, which places the heel on the +y side (a right-handed golfer).` |
| `src/shared/python/physics/impact_model/types.py:112` | `heuristic (''gear_effect_*''). ''None'' keeps the legacy term.` |
| `src/shared/python/physics/impact_model/utils.py:54` | `This legacy heuristic does not solve coupled club/ball angular momentum` |
| `src/shared/python/physics/impact_model/utils.py:66` | `h_scale: Heuristic horizontal scale [rad/m²]; not equipment calibration.` |
| `src/shared/python/physics/impact_model/utils.py:67` | `v_scale: Heuristic vertical scale [rad/m²]; not equipment calibration.` |
| `src/shared/python/physics/impact_model/utils.py:82` | `# Gear effect spin rate (uncalibrated heuristic relationship)` |
| `src/shared/python/physics/rigid_contact.py:302` | `normal impulse is always an admissible fallback for nonnegative friction.` |
| `src/shared/python/physics/rust_kernel.py:7` | `If the Rust wheel is not installed, a graceful fallback to pure-Python` |
| `src/shared/python/physics/rust_kernel.py:61` | `"pure-Python fallback. Rebuild with: %s",` |
| `src/shared/python/physics/rust_kernel.py:92` | `than ''MIN_PHYSICS_REVISION''; callers then use the Python fallback.` |
| `src/shared/python/physics/rust_kernel.py:97` | `# ── Fallback Types ────────────────────────────────────────────────────────────` |
| `src/shared/python/physics/rust_kernel.py:140` | `IntegratorConfig (Rust) or dict fallback.` |
| `src/shared/python/physics/rust_kernel.py:164` | `ContactParameters (Rust) or dict fallback.` |
| `src/shared/python/physics/rust_kernel.py:228` | `AirProperties (Rust) or dict fallback.` |
| `src/shared/python/physics/rust_kernel.py:275` | `BallProperties (Rust) or dict fallback.` |
| `src/shared/python/physics/rust_kernel.py:338` | `"backend": "rust" if _RUST_AVAILABLE else "python-fallback",` |
| `src/shared/python/physics/swing_ball_flight_pipeline.py:389` | `turf_material: Surface for the heuristic divot model (#15523).` |
| `src/shared/python/physics/swing_state_providers.py:18` | `* :class:'UnimplementedEngineProvider' — placeholder for engine-backed` |
| `src/shared/python/physics/swing_state_providers.py:255` | `"""Placeholder for engine-backed swing sourcing that does not exist yet.` |
| `src/shared/python/plot_style/colors.py:72` | `# Fallback: matplotlib older API` |
| `src/shared/python/plot_style/persistence.py:105` | `contain the referenced channel, a placeholder zero-length channel` |
| `src/shared/python/plot_style/renderers/matplotlib.py:492` | `# '_make_unit_cube_mesh' as unused (kept as a quick fallback for future` |
| `src/shared/python/plotting/base.py:40` | `# Fallback for when theme module is not available` |
| `src/shared/python/plotting/identity.py:112` | `callers can call this unconditionally without fabricating placeholder` |
| `src/shared/python/pose_estimation/mediapipe_gui.py:10` | `- MediaPipe library must be installed (graceful fallback if missing)` |
| `src/shared/python/pose_estimation/openpose_gui.py:10` | `- pyopenpose library must be installed (graceful fallback if missing)` |
| `src/shared/python/pose_interchange/adapters/pinocchio_reference.py:317` | `Otherwise it uses the NumPy fallback with the same callback boundary.` |
| `src/shared/python/pose_interchange/live_kinematics.py:77` | `file per engine, with a headless ''MockKinematicsService'' fallback` |
| `src/shared/python/pose_interchange/services/__init__.py:10` | `The fallback decision is made *at factory invocation time*, not at` |
| `src/shared/python/pose_interchange/services/_mock.py:1` | `"""Headless :class:'LiveKinematicsService' fallback.` |
| `src/shared/python/pose_interchange/services/pinocchio.py:10` | `fallback** for this engine:` |
| `src/shared/python/pose_interchange/services/pinocchio.py:16` | `* **No wheel installed, or PyPI placeholder installed** -- there is an` |
| `src/shared/python/pose_interchange/services/pinocchio.py:18` | `placeholder) that lacks :func:'buildModelFromUrdf'. We detect both` |
| `src/shared/python/pose_interchange/services/pinocchio.py:26` | `The fallback is exercised by` |
| `src/shared/python/pose_interchange/services/pinocchio.py:79` | `"""Return ''True'' if :mod:'pinocchio' is the real wheel, not the PyPI placeholder.` |
| `src/shared/python/pose_interchange/services/pinocchio.py:83` | `unrelated ''pinocchio'' 0.1 placeholder package on PyPI does not.` |
| `src/shared/python/pose_interchange/services/pinocchio.py:84` | `We treat the placeholder as "not importable" so` |
| `src/shared/python/pose_interchange/services/pinocchio.py:237` | `Intentional fallback: when the real ''pinocchio'' wheel is missing` |
| `src/shared/python/pose_interchange/services/pinocchio.py:238` | `-- or when the unrelated PyPI placeholder (''pinocchio'' 0.1, which` |
| `src/shared/python/pose_interchange/services/pinocchio.py:250` | `"(missing, or PyPI 0.1 placeholder); falling back to "` |
| `src/shared/python/pose_interchange/services/simscape.py:63` | `# ''_engine'' is typed as ''object / None'' so the ImportError fallback` |
| `src/shared/python/putting_dynamics/green_reading.py:3` | `Replaces the legacy engine's cross-slope heuristic and stimp speed` |
| `src/shared/python/realtime/ws_pubsub.py:10` | `fallback for environments where the Rust wheel is unavailable.` |
| `src/shared/python/reporting/_agentic_summary.py:148` | `When ''None'' or unavailable, the fallback template is used.` |
| `src/shared/python/reporting/_jinja_template.py:57` | `# Graceful fallback: simple ''{{ key }}'' substitution` |
| `src/shared/python/reporting/_jinja_template.py:65` | `# Minimal fallback: replace ''{{ key }}'' patterns` |
| `src/shared/python/reporting/swing_report/builder.py:143` | `placeholder 0.0 that no consumer can read as a value.` |
| `src/shared/python/reporting/swing_report/series_csv.py:89` | `because the report stores a placeholder there that is not data.` |
| `src/shared/python/security/env_validator.py:15` | `_assert_production_secrets()  # hard-fail on .env.example placeholder values` |
| `src/shared/python/security/env_validator.py:37` | `# Sentinel placeholder values shipped in '.env.example'.  If a user copies` |
| `src/shared/python/security/env_validator.py:100` | `# Check it's not a placeholder shipped in '.env.example' BEFORE the length` |
| `src/shared/python/security/env_validator.py:106` | `f"Secret key is using a known placeholder value ({key!r}). "` |
| `src/shared/python/security/env_validator.py:141` | `that matches a known placeholder shipped in ''.env.example'' (e.g.` |
| `src/shared/python/security/env_validator.py:150` | `matches a known placeholder.` |
| `src/shared/python/security/env_validator.py:157` | `f"Admin password is using a known placeholder value "` |
| `src/shared/python/security/env_validator.py:170` | `# Exact placeholder strings shipped in .env.example; never acceptable in production.` |
| `src/shared/python/security/env_validator.py:179` | `placeholder values that ship in .env.example.  These values are publicly` |
| `src/shared/python/security/env_validator.py:197` | `.env.example placeholder value.` |
| `src/shared/python/security/env_validator.py:206` | `"The current value matches the .env.example placeholder. "` |
| `src/shared/python/security/env_validator.py:218` | `"The current value matches the .env.example placeholder. "` |
| `src/shared/python/security/env_validator.py:267` | `"No GOLF_API_SECRET_KEY set. Using unsafe placeholder for development."` |
| `src/shared/python/security/env_validator.py:294` | `f"Admin password is using a known placeholder value "` |
| `src/shared/python/sg_optimizer/mdp/value_iteration.py:85` | `# Practical heuristic for Phase 1 — water/OB transitions are` |
| `src/shared/python/sg_optimizer/mdp/value_iteration.py:87` | `# a placeholder ensuring V remains finite.` |
| `src/shared/python/sg_optimizer/mdp/value_iteration.py:277` | `"""Distance-to-pin / 100-yd heuristic — admissible-ish warm start."""` |
| `src/shared/python/sg_optimizer/shot_model/baseline_model.py:1` | `"""Tour-baseline ''ShotOutcomeModel'' backend (the always-available fallback).` |
| `src/shared/python/sg_optimizer/shot_model/outcome.py:4` | `protocol only, so the tour-baseline Gaussian (quick fallback) and later` |
| `src/shared/python/sg_optimizer/shot_model/physics_simulator.py:73` | `fallback, the driver envelope, as ''launch_spin_envelope'' documents; that` |
| `src/shared/python/sg_optimizer/shot_model/physics_simulator.py:74` | `fallback is logged once per skill rather than taken silently.` |
| `src/shared/python/sg_optimizer/shot_model/physics_simulator.py:81` | `"the fallback (driver) spin envelope",` |
| `src/shared/python/sg_optimizer/shot_model/registry.py:50` | `"""Build the backend ''name''; unknown names fail closed (no silent fallback)."""` |
| `src/shared/python/sg_optimizer/shot_model/table_model.py:55` | `Clubs without a table cell fall back to ''fallback'' (the tour baseline), so` |
| `src/shared/python/sg_optimizer/shot_model/table_model.py:60` | `def __init__(self, table: DispersionTable, fallback: ShotOutcomeModel) -> None:` |
| `src/shared/python/sg_optimizer/shot_model/table_model.py:61` | `self.table, self.fallback = table, fallback` |
| `src/shared/python/sg_optimizer/shot_model/table_model.py:70` | `''None'' means the table does not cover the club (use the fallback).` |
| `src/shared/python/sg_optimizer/shot_model/table_model.py:86` | `return self.fallback.sample(player, shot, lie, conditions, rng, n)` |
| `src/shared/python/shadow_tracker/artifacts.py:151` | `# renameat2 unavailable: two-rename fallback with backup rollback.` |
| `src/shared/python/shadow_tracker/mask_records.py:133` | `"""True if mask originates from synthetic fallback fixture rather than verified observed inference."""` |
| `src/shared/python/shadow_tracker/segmentation.py:713` | `# Precondition fallback: ensure at least one foreground pixel for each if valid allows` |
| `src/shared/python/shadow_tracker/segmentation.py:859` | `"Synthetic silhouette fallback fixture (unobserved model output)"` |
| `src/shared/python/shadow_tracker/track_a_pose_pipeline.py:1` | `"""Track A historical-capture pose pipeline with 2h OpenPose cap and fallback."""` |
| `src/shared/python/shadow_tracker/track_a_pose_pipeline.py:305` | `"""Run Track A pipeline with 2h native OpenPose cap and separate fallback."""` |
| `src/shared/python/sidekick/agent/feature_discovery.py:38` | `module = _closest_importable(raw_module, fallback="sidekick.ui")` |
| `src/shared/python/sidekick/agent/feature_discovery.py:52` | `def _closest_importable(dotted: str, *, fallback: str) -> str:` |
| `src/shared/python/sidekick/agent/feature_discovery.py:58` | `if _is_importable(fallback):` |
| `src/shared/python/sidekick/agent/feature_discovery.py:59` | `return fallback` |
| `src/shared/python/sidekick/calculators/electrical/electrical_model.py:310` | `# Segment distances (uniform for trapezoidal approximation)` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:216` | `# Fallback constants for error handling` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:272` | `# fallback to the low-accuracy simplified correlations is observable by` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:355` | `# Fallback to best available if requested engine not available` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:483` | `return self._antoine_equation(temperature)  # Fallback` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:527` | `# Fallback to Buck equation` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:744` | `# Fallback values if transport properties not available` |
| `src/shared/python/sidekick/calculators/thermo/steam_engine.py:996` | `# Ideal gas approximation for steam` |
| `src/shared/python/sidekick/lab/bio/_c3d_marker_set.py:73` | `for the heuristic match to fire. Empty when name-only matching` |
| `src/shared/python/sidekick/lab/bio/_c3d_marker_set.py:87` | `# Detection priority order: name-based aliases first, then heuristic by` |
| `src/shared/python/sidekick/lab/bio/_c3d_marker_set.py:279` | `3. Heuristic coverage of required markers from ''POINT.LABELS''.` |
| `src/shared/python/sidekick/lab/bio/_c3d_marker_set.py:317` | `# Pass 2: heuristic detection on POINT.LABELS.` |
| `src/shared/python/sidekick/lab/bio/_c3d_marker_set.py:318` | `# Pass 2: heuristic detection on POINT.LABELS. Iterate in declared` |
| `src/shared/python/sidekick/lab/bio/_c3d_marker_set.py:326` | `"Detected marker set %s via grip/clubhead label heuristic",` |
| `src/shared/python/sidekick/lab/bio/_c3d_markers.py:48` | `# Heuristic: only flag suspiciously small positive coordinates. Negative` |
| `src/shared/python/sidekick/lab/bio/c3d_reader.py:53` | `# DbC imports — graceful fallback if contracts not available` |
| `src/shared/python/sidekick/latex_renderer.py:218` | `_log.debug("render_latex_label(%r) fallback to monospace text", latex_str)` |
| `src/shared/python/sidekick/notes_tab.py:86` | `# Minimal plain-text fallback` |
| `src/shared/python/sidekick/process_calculators/_acid_gas_calculator.py:192` | `except ImportError as e:  # pragma: no cover - fallback` |
| `src/shared/python/sidekick/process_calculators/_acid_gas_calculator.py:210` | `) as e:  # pragma: no cover - fallback` |
| `src/shared/python/sidekick/process_calculators/_syngas_compression_engine.py:38` | `"""Simple validation fallback."""` |
| `src/shared/python/sidekick/process_calculators/acid_gas_dewpoint_calculator.py:114` | `# Fallback to QWidget if BaseCalculatorWidget is not available` |
| `src/shared/python/sidekick/process_calculators/acid_gas_dewpoint_calculator.py:424` | `except ImportError as e:  # pragma: no cover - fallback` |
| `src/shared/python/sidekick/process_calculators/acid_gas_dewpoint_calculator.py:442` | `) as e:  # pragma: no cover - fallback` |
| `src/shared/python/sidekick/process_calculators/baghouse_calculator.py:59` | `"""Simple temperature conversion fallback."""` |
| `src/shared/python/sidekick/process_calculators/baghouse_calculator.py:118` | `"""Estimate Cp for gas mixture using ideal gas approximation.` |
| `src/shared/python/sidekick/process_calculators/baghouse_calculator.py:161` | `return float(CP_MASS_DEFAULT_FALLBACK)  # Default fallback` |
| `src/shared/python/sidekick/process_calculators/constants.py:808` | `# Default Cp fallback [J/(mol-K)]` |
| `src/shared/python/sidekick/process_calculators/constants.py:821` | `# Default molecular weight fallback [kg/mol]` |
| `src/shared/python/sidekick/process_calculators/constants.py:824` | `# Default Cp mass fallback [J/(kg-K)]` |
| `src/shared/python/sidekick/process_calculators/flare_calculator.py:156` | `gas_density = 1.0  # Fallback` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_legacy.py:104` | `is used as a fallback — only valid for air. Provide this` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_legacy.py:139` | `# NOTE: The Sutherland fallback uses air constants (T_ref=291.15 K,` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_legacy.py:168` | `# Swamee-Jain explicit approximation` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_legacy.py:174` | `friction_factor = 0.02  # Fallback` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/engine/_friction_factors.py:122` | `"""Calculate friction factor using Swamee-Jain explicit approximation.` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/engine/_friction_factors.py:210` | `"""Calculate friction factor using Haaland explicit approximation.` |
| `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/gas_properties.py:466` | `# Pitzer correlation (Abbott approximation)` |
| `src/shared/python/sidekick/process_calculators/scrubber_calculator.py:692` | `# Solution density approximation (increases with concentration)` |
| `src/shared/python/sidekick/process_calculators/syngas_compression_calculator.py:165` | `# Fallback to QWidget if BaseCalculatorWidget is not available` |
| `src/shared/python/sidekick/process_calculators/syngas_compression_calculator.py:173` | `# Import species database with fallback` |
| `src/shared/python/sidekick/process_calculators/syngas_compression_calculator.py:179` | `# Minimal fallback for standalone use` |
| `src/shared/python/sidekick/process_calculators/syngas_compression_engine.py:45` | `# Validation utility — graceful fallback for standalone use` |
| `src/shared/python/sidekick/process_calculators/syngas_compression_engine.py:56` | `"""Simple validation and normalization fallback."""` |
| `src/shared/python/sidekick/process_calculators/syngas_compression_engine.py:67` | `# Species database — graceful fallback for standalone use` |
| `src/shared/python/sidekick/process_calculators/syngas_water_calculator.py:505` | `# Derivative approximation` |
| `src/shared/python/sidekick/process_calculators/wgs_reactor_calculator.py:118` | `# Fallback for headless environments` |
| `src/shared/python/sidekick/process_calculators/wgs_reactor_calculator.py:125` | `# Try to import species database; provide fallback for standalone use` |
| `src/shared/python/sidekick/process_calculators/wgs_reactor_calculator.py:139` | `"""Minimal species data container for fallback database."""` |
| `src/shared/python/sidekick/process_calculators/wgs_reactor_calculator.py:146` | `"""Minimal species database fallback for standalone use."""` |
| `src/shared/python/sidekick/process_calculators/wgs_reactor_calculator.py:222` | `# Fallback to QWidget if BaseCalculatorWidget is not available` |
| `src/shared/python/sidekick/tests/calculators/electrical/test_electrical_model.py:151` | `"""Lines 101-106: external calculator raises → fallback to default model."""` |
| `src/shared/python/sidekick/tests/calculators/electrical/test_electrical_model.py:256` | `"""When colors dict is None, returns fallback."""` |
| `src/shared/python/sidekick/tests/process_calculators/test_syngas_compression_dedup.py:5` | `that the dead ''syngas_compression/'' placeholder subpackage no longer` |
| `src/shared/python/sidekick/tests/process_calculators/test_syngas_compression_dedup.py:42` | `"""The empty placeholder ''syngas_compression/'' subpackage is gone."""` |
| `src/shared/python/sidekick/tests/process_calculators/test_syngas_compression_dedup.py:45` | `"Dead placeholder subpackage should have been deleted (#3183)"` |
| `src/shared/python/sidekick/tests/process_calculators/test_wgs_reactor_calculator.py:85` | `# Need to manipulate the module attributes to test the fallback DB if it wasn't defined` |
| `src/shared/python/sidekick/tests/test_baghouse_calculator.py:86` | `assert cp > 0  # Returns fallback` |
| `src/shared/python/sidekick/tests/test_baghouse_calculator.py:344` | `# convert fallback function (lines 58-65, standalone mode only)` |
| `src/shared/python/sidekick/tests/test_baghouse_calculator.py:349` | `"""Tests that the local fallback convert() in baghouse works correctly."""` |
| `src/shared/python/sidekick/tests/test_data_processing_io.py:297` | `npy_path.write_bytes(b"placeholder")` |
| `src/shared/python/sidekick/tests/test_data_processing_io.py:336` | `mat_path.write_bytes(b"placeholder")` |
| `src/shared/python/sidekick/tests/test_data_processing_io.py:356` | `mat_path.write_bytes(b"placeholder")` |
| `src/shared/python/sidekick/tests/test_notes_tab.py:25` | `"""Test mistune markdown rendering fallback and plugin config."""` |
| `src/shared/python/sidekick/tests/test_selected_tab_panel.py:168` | `# Without provided content (uses fallback labels)` |
| `src/shared/python/sidekick/tests/test_syngas_water_calculator.py:9` | `- vapor_pressure_fast() fallback init (lines 421-424)` |
| `src/shared/python/sidekick/tests/test_syngas_water_calculator.py:110` | `# Delete the table to test the fallback re-init path` |
| `src/shared/python/sidekick/tests/test_unit_converter_widget.py:69` | `return ConversionResult(val, f, t)  # Fallback` |
| `src/shared/python/sidekick/ui/tools_sidebar/appearance.py:178` | `def _color(key: str, fallback: str) -> str:` |
| `src/shared/python/sidekick/ui/tools_sidebar/appearance.py:180` | `return str(candidate).strip() if is_hex_color(candidate) else fallback` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:1` | `"""Embedded chat runtime and fallback widgets for Sidekick."""` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:238` | `# Tools issue #2851: stash the import error so the fallback tab can` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:314` | `"""Build a diagnostic fallback widget for the chat tab.` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:316` | `Replaces the legacy single-label placeholder with a heading, the captured` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:402` | `# fallback in place but record success so users can re-open the tab.` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:404` | `"Chat dock rebuilt but sidebar tab swap failed; leaving fallback."` |
| `src/shared/python/sidekick/ui/tools_sidebar/jupyter_tab/availability.py:4` | `''nbformat'' is missing we substitute a placeholder widget that shows` |
| `src/shared/python/sidekick/ui/tools_sidebar/jupyter_tab/notebook_loader.py:4` | `any failure so the widget layer can present a clean placeholder.` |
| `src/shared/python/sidekick/ui/tools_sidebar/jupyter_tab/unavailable_widget.py:1` | `"""Placeholder shown when Jupyter dependencies are missing."""` |
| `src/shared/python/sidekick/ui/tools_sidebar/jupyter_tab/unavailable_widget.py:13` | `"""Compact placeholder explaining how to install the Jupyter extras.` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:15` | `:mod:'subprocess' pipe fallback when no PTY library is installed.` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:297` | `"""Non-interactive fallback when no PTY library is installed.` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:522` | `"""OS-level terminal tab backed by a PTY (or pipe fallback)."""` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:5` | `reports instead of placeholder data.` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:124` | `_logger.debug("reporting.generator is not available; using local fallback")` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:131` | `This is the offline fallback when no ''InsightsProvider'' or` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:270` | `# Synchronous local fallback` |
| `src/shared/python/sidekick/ui/tools_sidebar/tab_visibility.py:58` | `fallback = next(` |
| `src/shared/python/sidekick/ui/tools_sidebar/tab_visibility.py:66` | `return {fallback}` |
| `src/shared/python/signal_toolkit/signal_processing.py:437` | `Fallback if scipy.signal.morlet2 is unavailable.` |
| `src/shared/python/signal_toolkit/signal_processing.py:670` | `# Fallback to simple finite difference if too short` |
| `src/shared/python/signal_toolkit/signal_processing.py:794` | `# Fallback: Pure Python implementation` |
| `src/shared/python/signal_toolkit/signal_processing.py:937` | `# Fallback to pseudo-inverse if S is singular` |
| `src/shared/python/simulation_backends/batched.py:14` | `* :func:'cpu_batch_rollout' — a CPU fallback that loops single-env` |
| `src/shared/python/spatial_algebra/indexed_acceleration.py:88` | `# Choose tolerance based on magnitude (heuristic for joint vs task space)` |
| `src/shared/python/spatial_algebra/interface_ellipsoids.py:6` | `ellipsoid is only an inner approximation of it.  Epic #14038, CAP-0 (#14039).` |
| `src/shared/python/spatial_algebra/manipulability.py:11` | `- κ > 1e10: Automatic fallback to pseudoinverse (severe ill-conditioning)` |
| `src/shared/python/spatial_algebra/operational_space.py:223` | `The result is an ellipsoidal **inner approximation** of the zonotope` |
| `src/shared/python/spatial_algebra/pose6dof/rotations.py:188` | `nlerp-fallback threshold live in exactly one place (issue #7707).` |
| `src/shared/python/spatial_algebra/reference_frames.py:274` | `# Grip axis approximation (from first to last point in window)` |
| `src/shared/python/swing_comparison/metrics.py:117` | `(BackLeft/BackRight), "shoulder_line" (acromion fallback, includes` |
| `src/shared/python/swing_comparison/metrics.py:423` | `# Fallback to zero vector` |
| `src/shared/python/swing_comparison/metrics.py:463` | `only a fallback because it keeps rotating with the arms after impact.` |
| `src/shared/python/swing_comparison/metrics.py:715` | `inputs give NaN values and a reason; no fallback vector is substituted.` |
| `src/shared/python/swing_comparison/turn.py:44` | `#: A pair is only preferred over its fallback when at least this share of` |
| `src/shared/python/theme/tool_stylesheet.py:13` | `colour and what the fallback palette is.` |
| `src/shared/python/theme/tool_stylesheet.py:27` | `# Fallback palette, matching the existing dark-app default already used by` |
| `src/shared/python/theme/tool_stylesheet.py:51` | `def _resolve_color(attr: str, fallback: str) -> str:` |
| `src/shared/python/theme/tool_stylesheet.py:66` | `return fallback` |
| `src/shared/python/theme/tool_stylesheet.py:71` | `return fallback` |
| `src/shared/python/theme/tool_stylesheet.py:73` | `return str(colors.get(attr, fallback))` |
| `src/shared/python/theme/tool_stylesheet.py:74` | `return str(getattr(colors, attr, fallback))` |
| `src/shared/python/theme/tool_stylesheet.py:78` | `"""Return the resolved (live-theme-or-fallback) base colour tokens."""` |
| `src/shared/python/theme/tool_stylesheet.py:80` | `attr: _resolve_color(attr, fallback)` |
| `src/shared/python/theme/tool_stylesheet.py:81` | `for attr, fallback in _FALLBACK_COLORS.items()` |
| `src/shared/python/tour_baselines/coverage.py:317` | `observation_set="None (placeholder)",` |
| `src/shared/python/tour_baselines/qualification_profiles.py:194` | `"""Extract average club marker RMSE or fallback to whole marker RMSE."""` |
| `src/shared/python/tour_baselines/registry.py:558` | `"""Register unavailable placeholder models."""` |
| `src/shared/python/tour_baselines/registry.py:562` | `display_name="MyoSuite Body Placeholder",` |
| `src/shared/python/tour_baselines/registry.py:567` | `source_file="vendor/myosuite/placeholder",` |
| `src/shared/python/tour_baselines/registry.py:575` | `notes="Bundled myobody/myoupperbody are labeled placeholder models, not MyoSuite anatomy",` |
| `src/shared/python/tour_baselines/registry.py:582` | `display_name="OpenSim Golfer Placeholder",` |
| `src/shared/python/training/runtime/adapters/neural_motion.py:168` | `"""Write model weights placeholder and model card metadata."""` |
| `src/shared/python/training/runtime/adapters/pytorch_cvae.py:347` | `# Defensive fallback: nothing trained — return whatever we` |
| `src/shared/python/training/runtime/progress_sinks.py:45` | `progress, and as a placeholder when a runner is invoked without a` |
| `src/shared/python/ui/completion_vocab.py:134` | `* Physics engine names (config-sourced, with a hard-coded fallback)` |
| `src/shared/python/ui/qt/plotting.py:20` | `# can catch it and use their fallback logic.` |
| `src/shared/python/ui/qt/process_worker.py:25` | `# Fallback for headless environments or non-PyQt usage` |
| `src/shared/python/ui/qt/process_worker.py:35` | `"""Execute the thread work (no-op in fallback stub)."""` |
| `src/shared/python/ui/qt/process_worker.py:38` | `"""Wait for the thread to finish (no-op in fallback stub)."""` |
| `src/shared/python/ui/qt/widgets/document_reader.py:228` | `# Basic heuristic parsing to make LaTeX readable in the viewer` |
| `src/shared/python/ui/qt/widgets/document_reader.py:234` | `"""A simple heuristic parser to make latex source readable."""` |
| `src/shared/python/ui/qt/widgets/fsp_metrics_widget.py:61` | `absent, the summary line falls back to a placeholder.` |
| `src/shared/python/ui/tile_help.py:151` | `#: Fallback tile ids for windows that cannot declare ''HELP_TILE_ID''` |
| `src/shared/python/ui/tile_help.py:243` | `The fallback never claims "no documentation available" without saying` |
| `src/shared/python/ux/error_envelope.py:59` | `Raises :class:'UserFacingErrorError' if a placeholder is` |
| `src/shared/python/ux/error_envelope.py:73` | `f"missing substitution for placeholder {exc.args[0]!r} "` |
| `src/shared/python/validation_pkg/_data_fitting_solvers.py:185` | `Placeholder implementation - should be overridden for specific models.` |
| `src/shared/python/validation_pkg/data_fitting.py:351` | `# Sensitivity analysis (placeholder - requires model function)` |
| `src/shared/python/validation_pkg/data_fitting.py:355` | `"Sensitivity analysis is empty (placeholder). "` |
| `src/shared/python/version_info.py:10` | `3. Hardcoded fallback.` |
| `src/shared/python/visualization/fsp_renderer.py:271` | `# Fallback: another axis must work.` |
| `src/shared/python/workspace/necromatcher_impact_execution.py:43` | `Absence is recorded explicitly, never repaired through a simulation fallback.` |
| `src/shared/python/workspace/necromatcher_impact_worker.py:1` | `"""SDK-first owned replay impact/flight worker; no reference or flight fallback.` |
| `src/shared/python/workspace/optimization_training_workspace.py:188` | `f"Refusing placeholder metric {key}={literal} without backend evidence"` |
| `src/shared/python/workspace/optimization_training_workspace.py:356` | `Falls back to an explicit non-success placeholder (not a verified result)` |
| `src/shared/python/workspace/optimization_training_workspace.py:387` | `"""Deterministic heuristic preview — not an optimizer acceptance result."""` |
| `src/shared/python/workspace/optimization_training_workspace.py:420` | `status="placeholder",` |
| `src/shared/python/workspace/optimization_training_workspace.py:422` | `error_message="No optimization backend invoked; placeholder preview only",` |
| `src/tools/bunker_shot_gui/design.py:506` | `def _resolve(override: float / None, fallback: float) -> float:` |
| `src/tools/bunker_shot_gui/design.py:508` | `return fallback if override is None else float(override)` |
| `src/tools/bunker_shot_gui/objective.py:57` | `"a placeholder product and cannot rank designs as predictive"` |
| `src/tools/bunker_shot_gui/outcomes.py:302` | `objective. Neither alone is enough: a tight band around a placeholder` |
| `src/tools/bunker_shot_gui/outcomes.py:303` | `quantity is still a placeholder (#9239).` |
| `src/tools/bunker_shot_gui/particle_render_vtk.py:146` | `"""Glyph centres [mm]; masked particles hold a finite placeholder."""` |
| `src/tools/bunker_shot_gui/particle_render_vtk.py:305` | `The viewport, or the fallback carrying the reason.` |
| `src/tools/bunker_shot_gui/render.py:14` | `in perspective. That is a stated fallback, reported by :func:'viewport_fallback'` |
| `src/tools/bunker_shot_gui/render.py:132` | `# fallback is that a reader can undo it.` |
| `src/tools/bunker_shot_gui/render.py:584` | `"""Render one frame as a standalone figure -- the ADR-0027 fallback.` |
| `src/tools/bunker_shot_gui/render3d.py:21` | `or Rerun provider would consume -- so the fallback cannot quietly start` |
| `src/tools/bunker_shot_gui/render3d.py:540` | `def fallback(self) -> ViewportFallback:` |
| `src/tools/bunker_shot_gui/render3d.py:629` | `placeholder vertices here are replaced by the first` |
| `src/tools/bunker_shot_gui/render3d.py:639` | `placeholder = np.zeros((mesh.faces.shape[0], 3, 3), dtype=np.float64)` |
| `src/tools/bunker_shot_gui/render3d.py:641` | `placeholder,` |
| `src/tools/bunker_shot_gui/render3d.py:992` | `"""Render one frame as a standalone figure -- the ADR-0027 fallback.` |
| `src/tools/bunker_shot_gui/render3d_sand.py:258` | `Delegated to the volume, which both backends ask, so the fallback` |
| `src/tools/bunker_shot_gui/render3d_sand.py:363` | `upgrade cannot quietly show a different volume from the fallback.` |
| `src/tools/bunker_shot_gui/render3d_vtk.py:459` | `def fallback(self) -> ViewportFallback:` |
| `src/tools/bunker_shot_gui/render3d_vtk.py:537` | `from the fallback.` |
| `src/tools/bunker_shot_gui/render3d_vtk.py:784` | `# One source for both backends: a fallback and an upgrade that` |
| `src/tools/bunker_shot_gui/render_flight.py:11` | `banner with the reason and **no** line -- never a placeholder arc.` |
| `src/tools/bunker_shot_gui/sandvolume.py:4` | `matplotlib fallback, the VTK/PyVista upgrade and a test.` |
| `src/tools/bunker_shot_gui/sandvolume.py:447` | `Shared by both backends rather than composed in each: a fallback` |
| `src/tools/bunker_shot_gui/shot3d.py:170` | `from the other keeps the fallback and a future MeshCat view showing` |
| `src/tools/bunker_shot_gui/shot3d.py:647` | `One place, so the matplotlib fallback and the VTK backend cannot` |
| `src/tools/bunker_shot_gui/shot3d.py:978` | `it is the same object the matplotlib fallback in` |
| `src/tools/bunker_shot_gui/shot3d.py:979` | `:mod:'~.render3d' draws when none is -- so the fallback cannot drift` |
| `src/tools/bunker_shot_gui/uncertainty.py:86` | `"BALL_MOMENTUM_TRANSFER_EFFICIENCY is a stated placeholder of 0.5 "` |
| `src/tools/bunker_shot_gui/viewport_widgets.py:40` | `:mod:'~.render3d_vtk' instead of the :mod:'~.render3d' matplotlib fallback.` |
| `src/tools/bunker_shot_gui/viewport_widgets.py:310` | `self._fallback = self._vtk_artists.fallback` |
| `src/tools/bunker_shot_gui/viewport_widgets.py:427` | `view's plan-view fallback -- this reports whether VTK/PyVista was` |
| `src/tools/capture_rig/camera_setup_actions.py:26` | `"""Restore the selected setup; retain the existing checkout sample fallback."""` |
| `src/tools/capture_rig/layout_editor_canvas.py:71` | `placeholder=colors["group_bg"],` |
| `src/tools/capture_rig/layout_model.py:12` | `and :data:'DEFAULT_PALETTE' is a neutral fallback.` |
| `src/tools/capture_rig/layout_model.py:557` | `placeholder: BGR = (48, 48, 48)` |
| `src/tools/capture_rig/layout_model.py:690` | `canvas[y0:y1, x0:x1] = palette.placeholder` |
| `src/tools/capture_rig/layout_model.py:712` | `empty source shows the palette's placeholder; labels are drawn when the` |
| `src/tools/capture_rig/library_actions.py:29` | `fallback = Path(base) if base else Path.home() / "UpstreamDrift"` |
| `src/tools/capture_rig/library_actions.py:30` | `root = selected.value(LIBRARY_ROOT_KEY, str(fallback / "capture-library"), type=str)` |
| `src/tools/capture_rig/library_actions.py:31` | `return Path(root or fallback / "capture-library").expanduser().resolve()` |
| `src/tools/capture_rig/mosaic.py:303` | `producer never produced shows the placeholder. Preconditions:` |
| `src/tools/capture_rig/multiview.py:69` | `"placeholder": "group_bg",` |
| `src/tools/capture_rig/playback.py:64` | `#: fallback rate when a view's own fps is unknown; unified with the shared` |
| `src/tools/capture_rig/preview.py:484` | `"""Say the same thing about every view on the canvas placeholder."""` |
| `src/tools/capture_rig/view_windows.py:47` | `self.placeholder = QWidget(host)` |
| `src/tools/capture_rig/view_windows.py:48` | `layout = QVBoxLayout(self.placeholder)` |
| `src/tools/capture_rig/view_windows.py:57` | `self.placeholder.hide()` |
| `src/tools/capture_rig/view_windows.py:72` | `self.host.setCentralWidget(self.placeholder)` |
| `src/tools/capture_rig/view_windows.py:93` | `self.placeholder.hide()` |
| `src/tools/check_markdown_links.py:42` | `#: Placeholder syntax used inside documentation snippets, never a real path.` |
| `src/tools/code_quality_check.py:34` | `(re.compile(r"\b" + "TO" + "DO" + r"\b"), "TO" + "DO placeholder found"),` |
| `src/tools/code_quality_check.py:35` | `(re.compile(r"\b" + "FIX" + "ME" + r"\b"), "FIX" + "ME placeholder found"),` |
| `src/tools/code_quality_check.py:36` | `(re.compile("TRACKED" + "_TASK"), "TRACKED" + "_TASK placeholder found"),` |
| `src/tools/code_quality_check.py:37` | `(re.compile("TRACKED" + "_DEFECT"), "TRACKED" + "_DEFECT placeholder found"),` |
| `src/tools/code_quality_check.py:38` | `(re.compile(r"^\s*\.\.\.\s*$"), "Ellipsis placeholder"),` |
| `src/tools/code_quality_check.py:39` | `(re.compile(r"NotImplementedError"), "NotImplementedError placeholder"),` |
| `src/tools/code_quality_check.py:40` | `(re.compile(r"your.*here", re.IGNORECASE), "Template placeholder"),` |
| `src/tools/code_quality_check.py:41` | `(re.compile(r"insert.*here", re.IGNORECASE), "Template placeholder"),` |
| `src/tools/golf_simulation_suite/gui.py:15` | `layout.addWidget(QLabel("Golf Simulation Suite (GUI placeholder)"))` |
| `src/tools/golf_simulator/gui.py:28` | `"""Actionable fallback placeholder when PyQt6 or GUI dependencies are absent."""` |
| `src/tools/hmr2_sidecar/betas_bridge.py:7` | `generator then uses those betas verbatim instead of its heuristic` |
| `src/tools/iron_divot_report.py:1` | `"""JSON-safe presentation of the existing iron divot heuristic (#15523).` |
| `src/tools/launch_monitor_analytics/plot_canvas.py:28` | `colorbar's own axes -- cannot survive onto the placeholder state.` |
| `src/tools/matched_swing_browser/gif_frames.py:24` | `# play such frames at 100 ms, so the web player uses the same fallback.` |
| `src/tools/matlab_utilities/scripts/matlab_quality_check.py:79` | `# Pattern strings split to avoid CI placeholder detection` |
| `src/tools/matlab_utilities/scripts/matlab_quality_check.py:81` | `(r"\bTO" + r"DO\b", "Placeholder marker (TO-DO) found"),` |
| `src/tools/matlab_utilities/scripts/matlab_quality_check.py:82` | `(r"\bFIX" + r"ME\b", "Placeholder marker (FIX-ME) found"),` |
| `src/tools/matlab_utilities/scripts/matlab_quality_check.py:85` | `(r"<[A-Z_][A-Z0-9_]*>", "Angle bracket placeholder found"),` |
| `src/tools/matlab_utilities/scripts/matlab_quality_check.py:86` | `(r"\{\{.*?\}\}", "Template placeholder found"),` |
| `src/tools/model_explorer/_mujoco_viewer_backend.py:165` | `# Mesh files require external assets - use sphere placeholder` |
| `src/tools/model_explorer/_mujoco_viewer_backend.py:180` | `<body name="placeholder" pos="0 0 0.5">` |
| `src/tools/model_explorer/default_match.py:47` | `true only for the committed fallback.` |
| `src/tools/model_explorer/model_library.py:48` | `# Try to get list of descriptions (simple heuristic: attributes ending in _description)` |
| `src/tools/model_explorer/model_loader_dialog.py:1104` | `# Fallback for manual calls, though generic way is better` |
| `src/tools/model_explorer/mujoco_viewer.py:71` | `- Clear headless fallback messaging` |
| `src/tools/model_explorer/mujoco_viewer.py:191` | `# Headless fallback with clear messaging` |
| `src/tools/model_explorer/mujoco_viewer.py:216` | `"""Show a clear headless fallback message."""` |
| `src/tools/model_explorer/mujoco_viewer.py:237` | `"""Show a placeholder message."""` |
| `src/tools/model_explorer/mujoco_viewer.py:277` | `# Fallback to MJCF conversion if file loading fails` |
| `src/tools/model_explorer/results_session.py:45` | `"""Lower-case engine name, or ''None'' for empty or placeholder values."""` |
| `src/tools/model_explorer/results_session.py:135` | `a known engine token in the file stem or parent folder name. Placeholder` |
| `src/tools/model_explorer/urdf_code_editor.py:246` | `# Set placeholder` |
| `src/tools/model_explorer/visualization_widget.py:40` | `logger.info("MuJoCo not available, using fallback grid view")` |
| `src/tools/model_explorer/visualization_widget.py:391` | `This serves as a lightweight fallback viewer when full 3D engines` |
| `src/tools/model_explorer/visualization_widget.py:448` | `"""Set marker positions to render in the fallback view."""` |
| `src/tools/model_explorer/visualization_widget.py:578` | `painter.drawText(10, 50, "Grid View (Fallback)")` |
| `src/tools/model_explorer/visualization_widget.py:581` | `"""Paint the fallback visualization in regular headless-safe Qt paths."""` |
| `src/tools/model_explorer/visualization_widget.py:585` | `"""Paint the scene using QPainter for fallback visualization."""` |
| `src/tools/model_explorer/visualization_widget.py:678` | `# In the fallback grid view, we can't do proper ray-casting` |
| `src/tools/motion_matching/badge_utils.py:58` | `badge_text = "CLASSICAL FALLBACK"` |
| `src/tools/motion_matching/controller.py:305` | `"""Handle refusal with or without classical fallback."""` |
| `src/tools/motion_matching/controller.py:363` | `fallback_cb = QCheckBox("Allow classical fallback")` |
| `src/tools/motion_matching/gui.py:859` | `self.results.setText("Running matching pipeline (classical fallback)...")` |
| `src/tools/motion_matching/neural_cli.py:27` | `"""Neural disposition was rejected and classical fallback is disabled."""` |
| `src/tools/motion_matching/neural_cli.py:74` | `"""Fail closed when neural mode was rejected and fallback is disabled."""` |
| `src/tools/motion_matching/neural_cli.py:76` | `reason = disposition.reason or "neural run rejected with no classical fallback"` |
| `src/tools/motion_matching/pipeline.py:360` | `cmd.append("--no-neural-fallback")` |
| `src/tools/native_viewer_export/backends/_head.py:6` | `(the MuJoCo layer has a torso fallback; these native viewers draw the spec as` |
| `src/tools/native_viewer_export/backends/myosuite_compat.py:21` | `# Newest layout first; the 2.x location is the fallback.` |
| `src/tools/native_viewer_export/ball.py:70` | `#: ''strike["fallback"]'' when the strike placement failed and the ball stays` |
| `src/tools/native_viewer_export/ball.py:271` | `recorded ball (never moved), ''{"unavailable": reason, "fallback":` |
| `src/tools/native_viewer_export/ball.py:298` | `"fallback": FALLBACK_ADDRESS,` |
| `src/tools/native_viewer_export/ball.py:334` | `claims no contact and the panels keep their closest-approach fallback.` |
| `src/tools/native_viewer_export/core.py:886` | `fallback: dict[str, float] = {"address": 0.0}` |
| `src/tools/native_viewer_export/core.py:888` | `fallback["top"] = 0.5 * impact_s` |
| `src/tools/native_viewer_export/core.py:889` | `fallback["pelvis_reversal"] = 0.55 * impact_s` |
| `src/tools/native_viewer_export/core.py:890` | `fallback["impact"] = impact_s` |
| `src/tools/native_viewer_export/core.py:891` | `fallback["finish"] = max(end_s, impact_s)` |
| `src/tools/native_viewer_export/core.py:892` | `return event_caption_for_time(time_s, fallback)` |
| `src/tools/native_viewer_export/diagnostic_contract.py:7` | `are a contract violation, never a fallback.` |
| `src/tools/native_viewer_export/hand_nullspace_feed.py:206` | `f"dynamics; no approximation is substituted ({exc})"` |
| `src/tools/native_viewer_export/impact_factors.py:342` | `"no impact detected", unless the closest-approach fallback is on: then that` |
| `src/tools/native_viewer_export/overlay.py:246` | `return lambda point, _kind, fallback: (` |
| `src/tools/native_viewer_export/overlay.py:247` | `point.color if point.color is not None else fallback` |
| `src/tools/native_viewer_export/request_schema.py:56` | `"""The first settings group whose rules match, else the fallback group."""` |
| `src/tools/native_viewer_export/runner.py:119` | `''norm_share'' hand-load fallback aborts the run before anything renders.` |
| `src/tools/pose_studio/widgets/engine_picker.py:6` | `real wheel or the headless mock fallback.` |
| `src/tools/pose_studio/widgets/engine_picker.py:65` | `"fallback when the wheel is not installed), or 'error' (engine "` |
| `src/tools/pose_studio/widgets/view_3d.py:5` | `2. Canonical forward kinematics (fallback)` |
| `src/tools/pose_studio/widgets/view_3d.py:199` | `logger.debug("Service render failed, using FK fallback: %s", exc)` |
| `src/tools/qc_gates/strict_wiring.py:56` | `"""Resolved exporter wiring state and any non-strict fallback warnings."""` |
| `src/tools/qc_gates/strict_wiring.py:182` | `"""Resolve hand-load nullspace objective, rejecting norm-share fallback."""` |
| `src/tools/qc_gates/strict_wiring.py:196` | `f"'{REQUIRED_HAND_LOAD_OBJECTIVE}' is required (no norm-share fallback).",` |
| `src/tools/qc_gates/strict_wiring.py:249` | `"recorded as a fallback warning.",` |
| `src/tools/qc_gates/strict_wiring.py:279` | `violation (strict) or a recorded fallback warning (non-strict), never a` |
| `src/tools/shot_pattern_analysis/comparison.py:123` | `"Historical Control: Superseded Impact Approximation"` |
| `src/tools/shot_pattern_analysis/matched_config.py:20` | `parabolic face approximation. Off-face and nonairborne samples are invalid` |
| `src/tools/shot_pattern_analysis/matched_report_plots.py:430` | `"""Check if course scoring uses carry-as-final-lie approximation."""` |
| `src/tools/shot_pattern_analysis/matched_report_plots.py:681` | `"Carry-as-Final-Lie Approximation (No Roll or Hazards)."` |
| `src/tools/shot_pattern_analysis/physics.py:66` | `# physical direction; report zero spin with the simulator's unit fallback.` |
| `src/tools/shot_pattern_analysis/scoring.py:148` | `"""Return paper Eq. 5 p1 and an anchor-reconciled approximation to p3.` |
| `src/tools/shot_pattern_analysis/scoring.py:153` | `approximation, not an exact transcription of the published fit.` |
| `src/tools/shot_pattern_analysis/scoring.py:179` | `raise ValueError("putting approximation outside probability bounds")` |
| `src/tools/starting_pose_matcher/core.py:26` | `load_skeleton(json_path, fallback)   -> Skeleton` |
| `src/tools/starting_pose_matcher/core.py:36` | `the fallback skeletons from canonical joint angles instead of from` |
| `src/tools/starting_pose_matcher/core.py:273` | `# Skeleton fallback — derived from shared FK so the matcher tracks the` |
| `src/tools/starting_pose_matcher/core.py:339` | `:func:'reference_golfer_setup' so the matcher's Address fallback` |
| `src/tools/starting_pose_matcher/core.py:356` | `# Numbers are anchored relative to the Address fallback's hub Z (~0.345 m` |
| `src/tools/starting_pose_matcher/core.py:397` | `"""Return the fallback skeleton for a given pose name.` |
| `src/tools/starting_pose_matcher/core.py:541` | `# FK-derived fallback when the file isn't available.` |
| `src/tools/starting_pose_matcher/core.py:548` | `The fallback uses :func:'fallback_skeleton' which evaluates` |
| `src/tools/starting_pose_matcher/core.py:550` | `for Top of Backswing) — so the fallback tracks any future updates to` |
| `src/tools/starting_pose_matcher/core.py:569` | `"%s not found - using FK-derived fallback %s pose. Run "` |
| `src/tools/starting_pose_matcher/gui_main_widget.py:765` | `# Fallback: align endpoints linearly.` |
| `src/tools/starting_pose_matcher/live_view_controller.py:332` | `heuristic (pairs of consecutive markers) when the helper is absent` |
| `src/tools/starting_pose_matcher/live_view_controller.py:349` | `# Empty result -> fall through to consecutive-pairs fallback` |
| `src/tools/starting_pose_matcher/widgets/joint_slider_panel.py:10` | `the canonical fallback :data:'DEFAULT_JOINT_COORDS' otherwise.` |
| `src/tools/starting_pose_matcher/widgets/joint_slider_panel.py:50` | `# Canonical 23-coord humanoid set (Drake convention) used as the fallback` |
| `src/tools/starting_pose_matcher/widgets/save_fit_button.py:159` | `# Legacy fallback: some tests use plain dicts with "theta".` |
| `src/tools/swing_flight_pipeline/_embed_adapter.py:6` | `fallback on the module-level ''get_dockable_ui'' in ''gui.py''` |
| `src/tools/terrain_engine/gui.py:38` | `def _color(colors: Any, attr: str, fallback: str) -> str:` |
| `src/tools/terrain_engine/gui.py:40` | `return str(colors.get(attr, fallback))` |
| `src/tools/terrain_engine/gui.py:41` | `return str(getattr(colors, attr, fallback))` |
| `src/tools/training_controller/gui.py:332` | `"""Placeholder + live metrics canvas (or a note when matplotlib is absent)."""` |
| `src/tools/video_analyzer/analyzer.py:134` | `it to an actual video instead of a placeholder label.` |
| `src/tools/video_analyzer/gui.py:3` | `Replaces the former static "GUI placeholder" label (issue #8883): the` |
| `src/unreal_integration/__init__.py:42` | `# Import with graceful fallback for missing dependencies` |
| `src/unreal_integration/mesh_loader.py:709` | `# Fallback: basic GLTF JSON parsing` |
| `src/unreal_integration/skeleton_mapper.py:733` | `# algorithm and the nlerp-fallback threshold live in exactly one` |
### Exception Suppression — 741 Matches

| Source | Matched Source Text |
|---|---|
| `scripts/address_foot_progression_engines.py:428` | `except Exception as exc:  # noqa: BLE001 - an engine failure is reported, not hidden` |
| `scripts/build_humanoid_models.py:318` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/build_humanoid_models.py:408` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/check_alembic_drift.py:63` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/check_vendor_updates.py:156` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/chore/replace_prints.py:74` | `except Exception:  # noqa: BLE001` |
| `scripts/ci/check_clean_install_smoke.py:88` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/ci/check_clean_install_smoke.py:102` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/ci/check_clean_install_smoke.py:146` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/ci/check_error_handling_ratchet.py:6` | `* ''# noqa: BLE001'' — grandfathered blind ''except Exception''` |
| `scripts/ci/check_error_handling_ratchet.py:191` | `"  - Replace 'except Exception:' with 'narrow_catch(SpecificError,"` |
| `scripts/ci/check_motion_runtime.py:148` | `except Exception as exc:  # noqa: BLE001 - native imports vary by wheel` |
| `scripts/ci/check_motion_runtime.py:269` | `except Exception as exc:  # noqa: BLE001 - Pink's exception varies by release` |
| `scripts/ci/check_subsystem_status.py:82` | `except Exception as e:  # noqa: BLE001 - report any test failure as status` |
| `scripts/ci/export_pinocchio_force_overlay_evidence.py:343` | `except Exception:  # noqa: BLE001` |
| `scripts/ci/export_pinocchio_force_overlay_evidence.py:366` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/ci/export_video_force_overlay_evidence.py:322` | `except Exception:  # noqa: BLE001` |
| `scripts/ci/export_video_force_overlay_evidence.py:346` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/ci/import_built_rust_wheels.py:55` | `except Exception as exc:  # noqa: BLE001 - controlled backend error smoke.` |
| `scripts/ci/import_built_rust_wheels.py:93` | `except Exception as exc:  # noqa: BLE001 - controlled backend error smoke.` |
| `scripts/ci/import_built_rust_wheels.py:131` | `except Exception as exc:  # noqa: BLE001 - this is a fail-closed CI probe.` |
| `scripts/ci/run_full_mypy_baseline.py:139` | `with contextlib.suppress(ValueError):` |
| `scripts/ci/run_mypy.py:28` | `except Exception:  # noqa: BLE001` |
| `scripts/ci/run_mypy.py:46` | `except Exception:  # noqa: BLE001` |
| `scripts/ci/run_mypy.py:68` | `with contextlib.suppress(OSError):` |
| `scripts/ci/run_mypy.py:85` | `with contextlib.suppress(Exception):` |
| `scripts/ci/verify_installation.py:104` | `except Exception as exc:  # noqa: BLE001 - report, do not crash the report` |
| `scripts/db_migrate.py:158` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/diagnose_input_pose.py:76` | `except Exception as exc:  # noqa: BLE001 - inventory must surface any I/O failure` |
| `scripts/docker/explorer_cli.py:107` | `except Exception as exc:  # noqa: BLE001 - any GL failure is a preflight result` |
| `scripts/docker/explorer_cli.py:138` | `except Exception as exc:  # noqa: BLE001 - mujoco raises bare ValueError/Exception` |
| `scripts/docker/explorer_cli.py:378` | `except Exception as exc:  # noqa: BLE001 - a broken install is a report row` |
| `scripts/docker/explorer_cli.py:386` | `except Exception as exc:  # noqa: BLE001 - smoke failure is a report row` |
| `scripts/docker/install_features.py:198` | `except Exception:` |
| `scripts/grip_closure_report.py:37` | `except Exception as exc:  # noqa: BLE001 - any build failure is "unavailable"` |
| `scripts/inspect_opensim_vs_simscape.py:126` | `except Exception as exc:  # noqa: BLE001 — debug script` |
| `scripts/post_spec_reminder.py:262` | `except Exception as failure:  # noqa: BLE001 - fail-safe reporting boundary` |
| `scripts/pytest_quarantine.py:287` | `except Exception as err:` |
| `scripts/render_force_overlay_gallery.py:354` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/research/proximal_distal_energy/articulated_ground_atlas.py:387` | `except Exception as error:` |
| `scripts/research/proximal_distal_energy/articulated_shaft_atlas.py:275` | `except Exception as error:` |
| `scripts/research/proximal_distal_energy/articulated_shaft_atlas.py:360` | `except Exception as error:` |
| `scripts/research/proximal_distal_energy/optimize_article_pdf.py:106` | `except Exception:` |
| `scripts/research/shot_pattern_analysis/build_pdf.py:100` | `except Exception as exc:` |
| `scripts/research/shot_pattern_analysis/vector_inspection.py:193` | `except Exception as exc:` |
| `scripts/research/shot_pattern_analysis/vector_inspection.py:327` | `except Exception as exc:` |
| `scripts/run_agent_api_conformance.py:115` | `except Exception as exc:  # noqa: BLE001 — record any MCP tool failure` |
| `scripts/run_cross_engine_leaderboard.py:299` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/run_cross_engine_leaderboard.py:492` | `except Exception:  # noqa: BLE001 - we want a clean honest skip message` |
| `scripts/run_cross_engine_leaderboard.py:519` | `except Exception as exc:  # noqa: BLE001` |
| `scripts/run_cross_option_leaderboard.py:401` | `except Exception:  # noqa: BLE001` |
| `scripts/scan_for_incomplete_code.py:46` | `except Exception as e:  # noqa: BLE001, F841` |
| `src/__init__.py:72` | `except Exception:` |
| `src/api/auth/dependencies.py:288` | `except Exception:  # noqa: BLE001 - refund any protected-operation failure.` |
| `src/api/auth/ws_auth.py:192` | `except Exception as exc:  # noqa: BLE001` |
| `src/api/database.py:191` | `with contextlib.suppress(StopIteration):` |
| `src/api/middleware/upload_limits.py:83` | `except Exception:` |
| `src/api/middleware/upload_limits.py:84` | `with contextlib.suppress(FileNotFoundError, OSError):` |
| `src/api/route_registry.py:163` | `except Exception as exc:  # noqa: BLE001 - hand off to the refund path` |
| `src/api/route_registry.py:164` | `with contextlib.suppress(StopIteration):` |
| `src/api/route_registry.py:168` | `with contextlib.suppress(StopIteration):` |
| `src/api/routes/character_builder.py:163` | `except Exception as exc:` |
| `src/api/routes/chat_ws.py:216` | `except Exception:  # noqa: BLE001` |
| `src/api/routes/chat_ws.py:241` | `except Exception:  # noqa: BLE001` |
| `src/api/routes/chat_ws.py:247` | `with contextlib.suppress(` |
| `src/api/routes/data_explorer.py:218` | `except Exception:` |
| `src/api/routes/data_explorer.py:442` | `with contextlib.suppress(Exception):` |
| `src/api/routes/physics.py:638` | `except Exception:` |
| `src/api/routes/physics.py:639` | `with contextlib.suppress(OSError):` |
| `src/api/routes/realtime.py:143` | `except Exception:  # noqa: BLE001` |
| `src/api/routes/realtime.py:176` | `except Exception:  # noqa: BLE001` |
| `src/api/routes/simulation.py:103` | `except Exception as exc:` |
| `src/api/routes/simulation_ws.py:643` | `except Exception:` |
| `src/api/routes/simulation_ws.py:747` | `with contextlib.suppress(asyncio.CancelledError):` |
| `src/api/routes/simulation_ws.py:847` | `with contextlib.suppress(asyncio.CancelledError):` |
| `src/api/routes/simulation_ws.py:971` | `with contextlib.suppress(ConnectionError, TimeoutError, OSError):` |
| `src/api/routes/simulation_ws.py:974` | `with contextlib.suppress(ConnectionError, TimeoutError, OSError):` |
| `src/api/routes/swing_objectives.py:61` | `except Exception as exc:` |
| `src/api/routes/swing_objectives.py:232` | `except Exception as exc:` |
| `src/api/routes/theme.py:87` | `except Exception as exc:  # noqa: BLE001` |
| `src/api/services/chat_service.py:284` | `except Exception as exc:  # noqa: BLE001` |
| `src/api/services/chat_service.py:521` | `except Exception as exc:  # noqa: BLE001` |
| `src/api/services/chat_service.py:580` | `except Exception as exc:  # noqa: BLE001` |
| `src/api/services/chat_service.py:722` | `except Exception as e:  # noqa: BLE001` |
| `src/api/services/chat_service.py:849` | `except Exception as e:  # noqa: BLE001` |
| `src/api/services/simulation_service.py:818` | `except Exception:` |
| `src/api/services/simulation_service.py:1050` | `except Exception:  # noqa: BLE001 - background task boundary (#8009)` |
| `src/bunkershot3d/io/schema.py:756` | `except Exception:` |
| `src/deployment/realtime/controller.py:420` | `except Exception:` |
| `src/deployment/realtime/controller.py:471` | `except Exception:` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/evaluate_matching_workflow.py:732` | `except Exception as exc:  # pragma: no cover - best effort  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/evaluate_matching_workflow.py:763` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:98` | `except Exception:  # noqa: BLE001 — best-effort discovery` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:252` | `except Exception as exc:  # noqa: BLE001 — matplotlib optional` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:293` | `except Exception as exc:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/replay_matching_workflow.py:201` | `except Exception as exc:  # noqa: BLE001 - any MATLAB error must surface` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/replay_matching_workflow.py:208` | `except Exception:  # noqa: BLE001 - best effort shutdown` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:193` | `except Exception as e:  # pragma: no cover - depends on local MATLAB` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:207` | `except Exception as e:  # pragma: no cover` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:219` | `except Exception:  # pragma: no cover - shutdown best-effort` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:235` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:275` | `except Exception as e:` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:305` | `except Exception as e:` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:362` | `except Exception as e:` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:406` | `except Exception as e:` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py:417` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/tests/conftest.py:84` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/golf_gui_r0/golf_main_application.py:751` | `with contextlib.suppress(RuntimeError, ValueError, AttributeError):` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/__init__.py:15` | `with contextlib.suppress(ImportError):` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/_embed_adapter.py:72` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/c3d_viewer.py:122` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/c3d_viewer.py:227` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/_viewer_3d_forces.py:180` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/_viewer_3d_forces.py:186` | `except Exception:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/_viewer_3d_forces.py:251` | `except Exception as e:  # noqa: BLE001` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_tab.py:312` | `except Exception:  # pragma: no cover - optional dep  # noqa: BLE001` |
| `src/engines/__init__.py:41` | `with contextlib.suppress(ImportError):` |
| `src/engines/lower_body_model/launch_pyqt6.py:357` | `except Exception as e:  # noqa: BLE001 — caller-supplied data may be any type` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing.py:301` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:606` | `except Exception:  # pragma: no cover - solver-driven  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:679` | `except Exception:  # pragma: no cover - pydrake-version dependent  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:872` | `except Exception as exc:  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:964` | `except Exception:  # pragma: no cover - solver-dependent  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:996` | `except Exception:  # pragma: no cover - solver-driven  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:368` | `except Exception:  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/motion_matching/viz/render_trajectory_overlay.py:423` | `except Exception:  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/src/__init__.py:23` | `# ''contextlib.suppress(ImportError)'' so importing this package keeps` |
| `src/engines/physics_engines/drake/python/src/__init__.py:26` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/drake/python/src/_embed_adapter.py:7` | `:func:'contextlib.suppress' so headless environments (no PyQt6, no` |
| `src/engines/physics_engines/drake/python/src/_embed_adapter.py:72` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/drake/python/src/drake_analysis.py:17` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/drake/python/src/drake_gui_analysis.py:166` | `with contextlib.suppress(ValueError):` |
| `src/engines/physics_engines/drake/python/src/drake_gui_app.py:595` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/engines/physics_engines/drake/python/src/drake_meshcat_sink.py:26` | `except Exception:` |
| `src/engines/physics_engines/mujoco/docker/gui/deepmind_control_suite_MuJoCo_GUI.py:65` | `with contextlib.suppress(RuntimeError, ValueError, AttributeError):` |
| `src/engines/physics_engines/mujoco/docker/gui/golf_gui_docker.py:268` | `with contextlib.suppress(RuntimeError, ValueError, AttributeError):` |
| `src/engines/physics_engines/mujoco/docker/gui/golf_gui_styles.py:15` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/sim.py:684` | `with contextlib.suppress(KeyError):` |
| `src/engines/physics_engines/mujoco/python/hand_mobility.py:154` | `except Exception:` |
| `src/engines/physics_engines/mujoco/python/humanoid_launcher.py:255` | `except Exception as e:` |
| `src/engines/physics_engines/mujoco/python/motion_matching/_model_builder.py:151` | `except Exception as exc:  # noqa: BLE001 - cache poisoning is recoverable` |
| `src/engines/physics_engines/mujoco/python/motion_matching/synthesize.py:301` | `except Exception:  # pragma: no cover - registration is best-effort` |
| `src/engines/physics_engines/mujoco/python/motion_matching/viz/render_swing.py:359` | `except Exception as exc:  # noqa: BLE001` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/__init__.py:102` | `# registry on import. Wrapped in ''contextlib.suppress(ImportError)''` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/__init__.py:109` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_embed_adapter.py:79` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/core/main_widget.py:104` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/core/main_widget.py:116` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/core/main_widget.py:127` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/core/main_window.py:100` | `except Exception:` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/core/main_window.py:110` | `except Exception:` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/core/main_window.py:122` | `except Exception:` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/recording_library.py:619` | `with contextlib.suppress(Exception):` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/sim_rendering_mixin.py:54` | `except Exception:  # noqa: BLE001 - see contract note above` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/sim_rendering_mixin.py:464` | `except Exception as exc:  # noqa: BLE001` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/urdf_io.py:87` | `with contextlib.suppress(AttributeError):` |
| `src/engines/physics_engines/myosuite/python/__init__.py:6` | `:func:'contextlib.suppress' so headless contexts (no PyQt6, no` |
| `src/engines/physics_engines/myosuite/python/__init__.py:17` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/myosuite/python/_embed_adapter.py:8` | `:func:'contextlib.suppress' so headless contexts (no PyQt6, no` |
| `src/engines/physics_engines/myosuite/python/_embed_adapter.py:79` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/myosuite/python/native_direct_model_replay.py:995` | `except Exception:` |
| `src/engines/physics_engines/myosuite/python/perturbation/analyzer.py:246` | `except Exception as exc:  # noqa: BLE001` |
| `src/engines/physics_engines/opensim/python/__init__.py:6` | `:func:'contextlib.suppress' so the package keeps importing in headless` |
| `src/engines/physics_engines/opensim/python/__init__.py:14` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/opensim/python/_embed_adapter.py:8` | `:func:'contextlib.suppress' so headless environments (no PyQt6, no` |
| `src/engines/physics_engines/opensim/python/_embed_adapter.py:81` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/opensim/python/motion_matching/fit_multistart.py:121` | `except Exception as exc:  # noqa: BLE001 - captured for diagnostics` |
| `src/engines/physics_engines/opensim/python/motion_matching/fit_swing.py:294` | `except Exception:  # noqa: BLE001 - logged + re-raised` |
| `src/engines/physics_engines/opensim/python/motion_matching/prescribed_controller.py:93` | `except Exception as exc:  # noqa: BLE001 -- optional OpenSim bindings vary` |
| `src/engines/physics_engines/opensim/python/motion_matching/simulate.py:553` | `except Exception:  # noqa: BLE001 -- defensive against SWIG quirks` |
| `src/engines/physics_engines/opensim/python/native_buet_hamner_assembly.py:407` | `except Exception:` |
| `src/engines/physics_engines/opensim/python/native_mtp_reduction.py:553` | `except Exception:` |
| `src/engines/physics_engines/opensim/python/native_subtalar_reduction.py:435` | `except Exception:` |
| `src/engines/physics_engines/opensim/python/opencap_import_action.py:213` | `except Exception as exc:` |
| `src/engines/physics_engines/opensim/python/opencap_import_action.py:268` | `except Exception as exc:` |
| `src/engines/physics_engines/opensim/python/opensim_golf/core.py:147` | `except Exception as e:  # noqa: BLE001 — convert any error to OpenSimModelLoadError` |
| `src/engines/physics_engines/opensim/python/opensim_golf/fk.py:130` | `except Exception as exc:  # noqa: BLE001 — surface OpenSim errors uniformly` |
| `src/engines/physics_engines/opensim/python/opensim_golf/fk.py:160` | `except Exception as exc:  # noqa: BLE001 — OpenSim raises generic errors` |
| `src/engines/physics_engines/opensim/python/opensim_gui.py:45` | `with contextlib.suppress(Exception):` |
| `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:347` | `with contextlib.suppress(ValueError, RuntimeError, TypeError):` |
| `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:377` | `with contextlib.suppress(ValueError, RuntimeError, TypeError):` |
| `src/engines/physics_engines/opensim/python/tour_matching/cli.py:63` | `except Exception as exc:` |
| `src/engines/physics_engines/opensim/python/tour_matching/native_muscle_effort_adapter.py:772` | `except Exception:` |
| `src/engines/physics_engines/opensim/python/tour_matching/native_muscle_effort_runtime.py:104` | `except Exception as error:  # noqa: BLE001 - native failures may partially advance the plant` |
| `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py:65` | `with contextlib.suppress(RuntimeError, ValueError, AttributeError):` |
| `src/engines/physics_engines/pinocchio/python/dtack/ik/pink_solver.py:152` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/dtack/ik/pink_solver.py:163` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/geppetto_viewer.py:103` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/geppetto_viewer.py:129` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/geppetto_viewer.py:197` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/meshcat_viewer.py:78` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/meshcat_viewer.py:108` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/meshcat_viewer.py:158` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/meshcat_viewer.py:177` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/full_body_fit.py:509` | `except Exception:  # pragma: no cover - scipy absent` |
| `src/engines/physics_engines/pinocchio/python/full_body_fit.py:921` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/recovery_harness.py:254` | `except Exception as exc:  # noqa: BLE001  -- harness reports any failure` |
| `src/engines/physics_engines/pinocchio/python/native_candidate_viewer.py:159` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/pink_tasks.py:306` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/pink_tasks.py:657` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/pink_tasks.py:677` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/pink_tasks.py:704` | `except Exception:` |
| `src/engines/physics_engines/pinocchio/python/pink_trajectory.py:386` | `except Exception as exc:` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/__init__.py:23` | `# registry on import. Wrapped in ''contextlib.suppress(ImportError)''` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/__init__.py:29` | `with contextlib.suppress(ImportError):` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/_embed_adapter.py:84` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui.py:440` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui.py:442` | `except Exception:  # pragma: no cover - defensive` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pinocchio_visualization_mixin.py:193` | `with contextlib.suppress(RuntimeError, ValueError, AttributeError):` |
| `src/engines/preflight.py:489` | `# classes only — do not use bare ''except Exception'' (BLE001 ratchet).` |
| `src/engines/simscape/_engine_pool.py:116` | `except Exception as exc_inner:  # noqa: BLE001 - propagated below` |
| `src/engines/simscape/_engine_pool.py:159` | `except Exception:  # noqa: BLE001 - shutdown best-effort` |
| `src/engines/simscape/_pool_worker.py:86` | `except Exception:  # noqa: BLE001 - shutdown best-effort` |
| `src/engines/simscape/_simscape_io.py:95` | `except Exception as exc:  # noqa: BLE001 - wrap as SimscapeSimulationError` |
| `src/engines/simscape/adapter.py:349` | `except Exception as exc:  # noqa: BLE001 - wrap MATLAB error` |
| `src/engines/simscape/adapter.py:376` | `except Exception as exc:  # noqa: BLE001 - wrap MATLAB error` |
| `src/engines/simscape/adapter.py:475` | `except Exception as exc:  # noqa: BLE001 - wrap MATLAB error` |
| `src/engines/simscape/adapter.py:520` | `except Exception as exc:  # noqa: BLE001 - wrap MATLAB error` |
| `src/engines/simscape/adapter.py:580` | `except Exception as exc:  # noqa: BLE001 - wrap MATLAB error` |
| `src/engines/simscape/adapter.py:1068` | `except Exception as exc:  # noqa: BLE001 - wrap MATLAB error` |
| `src/engines/simscape/adapter.py:1137` | `except Exception:  # noqa: BLE001 - shutdown best-effort` |
| `src/launchers/_dockable_resolution.py:101` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/_launcher_navigation_ui.py:782` | `except Exception:  # noqa: BLE001` |
| `src/launchers/_launcher_navigation_ui.py:802` | `except Exception:  # noqa: BLE001` |
| `src/launchers/_launcher_top_bar_ui.py:576` | `with contextlib.suppress(AttributeError, KeyError):` |
| `src/launchers/adapters/swing_objective_lab_embed.py:77` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/chat_history/chat_history_service.py:142` | `except Exception:` |
| `src/launchers/chat_history/chat_history_service.py:171` | `except Exception:  # noqa: BLE001` |
| `src/launchers/chat_history/chat_history_service.py:178` | `except Exception:  # noqa: BLE001` |
| `src/launchers/chat_history/chat_history_service.py:195` | `except Exception:  # noqa: BLE001 — import-time failures must not crash UI` |
| `src/launchers/cross_engine_dashboard.py:207` | `except Exception:  # pragma: no cover - missing presets package  # noqa: BLE001` |
| `src/launchers/cross_engine_dashboard.py:629` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/cross_engine_dashboard.py:958` | `with contextlib.suppress(KeyError):  # pragma: no cover - defensive` |
| `src/launchers/document_proxy.py:41` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/drake_dashboard.py:18` | `# bare ''except Exception'' per ADR-0016 / narrow_catch while still covering` |
| `src/launchers/embedded_host.py:150` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:159` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:176` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:193` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:205` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:213` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:224` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:232` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_host.py:246` | `except Exception:  # pragma: no cover - defensive` |
| `src/launchers/embedded_tool_bootstrap.py:157` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/embedded_tool_bootstrap.py:173` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/exercise_dashboard.py:26` | `# Narrower than bare ''except Exception'' per ADR-0016 / narrow_catch, while` |
| `src/launchers/exercise_dashboard.py:186` | `except Exception as error:  # noqa: BLE001 - optional engine boundary` |
| `src/launchers/external_tools_adapter.py:195` | `except Exception as e:` |
| `src/launchers/hover_copy_browser.py:47` | `except Exception:  # noqa: BLE001` |
| `src/launchers/integrations_health_data.py:242` | `except Exception as exc:  # noqa: BLE001` |
| `src/launchers/integrations_health_panel.py:159` | `except Exception as exc:  # noqa: BLE001` |
| `src/launchers/integrations_health_panel.py:225` | `except Exception as exc:  # noqa: BLE001` |
| `src/launchers/launcher_diagnostics.py:215` | `except Exception:  # noqa: BLE001` |
| `src/launchers/launcher_diagnostics.py:236` | `except Exception:  # noqa: BLE001` |
| `src/launchers/launcher_diagnostics.py:251` | `except Exception:  # noqa: BLE001` |
| `src/launchers/launcher_diagnostics.py:536` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_dialogs.py:232` | `except Exception as exc:  # noqa: BLE001 — bubble via toast` |
| `src/launchers/launcher_dialogs.py:282` | `except Exception as exc:  # noqa: BLE001 - show through toast path` |
| `src/launchers/launcher_dialogs.py:298` | `except Exception as exc:  # noqa: BLE001` |
| `src/launchers/launcher_model_handlers.py:140` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_model_handlers.py:444` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_model_handlers.py:541` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_model_handlers.py:955` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_sidekick_sidebar.py:297` | `with contextlib.suppress(Exception):` |
| `src/launchers/launcher_sidekick_sidebar.py:396` | `with contextlib.suppress(RuntimeError, ValueError, TypeError):` |
| `src/launchers/launcher_simulation.py:544` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_simulation.py:559` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_simulation.py:603` | `except Exception as e:` |
| `src/launchers/launcher_simulation.py:962` | `except Exception as e:` |
| `src/launchers/launcher_simulation.py:1024` | `except Exception as e:` |
| `src/launchers/launcher_simulation.py:1057` | `except Exception as e:` |
| `src/launchers/launcher_ui_setup.py:968` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/launcher_ui_setup.py:971` | `with contextlib.suppress(KeyError):` |
| `src/launchers/library_widget.py:85` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/library_widget.py:108` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/library_widget.py:139` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/library_widget.py:154` | `except Exception as e:  # noqa: BLE001` |
| `src/launchers/managed_process.py:181` | `with contextlib.suppress(subprocess.TimeoutExpired):` |
| `src/launchers/managed_process.py:268` | `with contextlib.suppress(OSError):` |
| `src/launchers/model_card.py:397` | `except Exception:  # pragma: no cover — defensive UI` |
| `src/launchers/mujoco_dashboard.py:22` | `# AttributeError). Narrower than bare ''except Exception'' per ADR-0016 /` |
| `src/launchers/pinocchio_dashboard.py:18` | `# bare ''except Exception'' per ADR-0016 / narrow_catch while still covering` |
| `src/launchers/preferences/terminal_section.py:39` | `except Exception as exc:  # noqa: BLE001 — fallback must not crash prefs` |
| `src/launchers/settings_runtime.py:69` | `"        except Exception:\n"` |
| `src/launchers/settings_runtime.py:126` | `except Exception as exc:` |
| `src/launchers/settings_runtime.py:145` | `with contextlib.suppress(TypeError):  # already disconnected` |
| `src/launchers/startup_phases.py:320` | `except Exception as exc:  # noqa: BLE001 - provider code may raise anything; the failure is recorded as structured diagnostics, never dropped` |
| `src/launchers/upstream_drift_launcher.py:592` | `with contextlib.suppress(ImportError):` |
| `src/launchers/upstream_drift_launcher.py:1009` | `with contextlib.suppress(TypeError, RuntimeError):` |
| `src/launchers/upstream_drift_launcher.py:1145` | `with contextlib.suppress(TypeError, RuntimeError):` |
| `src/launchers/workspace_navigation.py:402` | `except Exception:  # noqa: BLE001` |
| `src/learning/sim2real/_simscape_compat.py:146` | `except Exception:  # noqa: BLE001 - dof unavailable pre-load` |
| `src/learning/sim2real/domain_randomization.py:159` | `with contextlib.suppress(` |
| `src/learning/sim2real/system_identification.py:181` | `with contextlib.suppress(` |
| `src/motion_capture/acquisition_receipt.py:421` | `except Exception as exc:` |
| `src/motion_capture/acquisition_receipt.py:445` | `except Exception as exc:` |
| `src/motion_capture/c3d_simscape_preview.py:184` | `except Exception as e:  # noqa: BLE001` |
| `src/motion_capture/freemocap_ingest/launcher.py:257` | `except Exception as e:` |
| `src/motion_capture/opencap_ingest/launcher.py:360` | `except Exception as exc:` |
| `src/motion_capture/simscape_c3d_video_overlay.py:186` | `except Exception as exc:` |
| `src/motion_capture/simscape_c3d_video_overlay.py:191` | `except Exception as exc:` |
| `src/robotics/locomotion/gait_state_machine.py:392` | `with contextlib.suppress(RuntimeError, ValueError, OSError):` |
| `src/shared/models/myosuite/examples/train_elbow_policy.py:138` | `with contextlib.suppress(RuntimeError, OSError, AttributeError):` |
| `src/shared/python/_seam_redirect.py:180` | `except Exception:  # noqa: BLE001 - metadata backends may raise anything; treat as absent` |
| `src/shared/python/ai/adapters/anthropic_adapter.py:301` | `except Exception:  # noqa: BLE001 - any provider failure → fallback` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:154` | `except Exception as e:  # noqa: BLE001 - catch unexpected errors during executable validation` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:247` | `except Exception as e:  # noqa: BLE001 - adapter error boundary delegates to _handle_error` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:334` | `except Exception as e:  # noqa: BLE001 - stream error boundary yields error chunk` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:349` | `except Exception:  # noqa: BLE001 - best-effort reaping` |
| `src/shared/python/ai/adapters/cli_provider_setup.py:242` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/cline_adapter.py:141` | `except Exception as e:` |
| `src/shared/python/ai/adapters/ollama_adapter.py:253` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/ollama_adapter.py:332` | `except Exception as e:` |
| `src/shared/python/ai/adapters/ollama_adapter.py:393` | `except Exception:  # noqa: BLE001 - any failure → static catalogue` |
| `src/shared/python/ai/adapters/ollama_adapter.py:464` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/ollama_adapter.py:600` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/ollama_adapter.py:640` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/openai_adapter.py:334` | `except Exception:  # noqa: BLE001 - any provider failure → fallback` |
| `src/shared/python/ai/adapters/rust_adapter.py:122` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/rust_adapter.py:290` | `except Exception as e:` |
| `src/shared/python/ai/adapters/rust_adapter.py:343` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/rust_adapter.py:368` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/rust_adapter.py:396` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/adapters/rust_adapter.py:438` | `except Exception as e:` |
| `src/shared/python/ai/auth/authentication.py:280` | `with contextlib.suppress(OSError, RuntimeError, AttributeError):` |
| `src/shared/python/ai/gui/_provider_config_widgets.py:243` | `except Exception as e:  # noqa: BLE001 - GUI status display` |
| `src/shared/python/ai/gui/assistant/panel.py:120` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/gui/assistant/panel.py:272` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/gui/assistant_panel.py:269` | `except Exception as exc:  # noqa: BLE001 - best-effort persistence` |
| `src/shared/python/ai/gui/assistant_panel.py:387` | `except Exception as exc:  # noqa: BLE001 - best-effort refresh` |
| `src/shared/python/ai/gui/assistant_panel.py:421` | `with contextlib.suppress(TypeError):` |
| `src/shared/python/ai/gui/assistant_panel.py:652` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/gui/assistant_widgets.py:301` | `except Exception as exc:  # noqa: BLE001 - propagate across threads` |
| `src/shared/python/ai/gui/session_manager.py:91` | `except Exception as e:  # noqa: BLE001 - defensive migration of legacy file` |
| `src/shared/python/ai/gui/session_manager.py:145` | `except Exception as e:  # noqa: BLE001 - skip corrupted session files during listing` |
| `src/shared/python/ai/gui/session_manager.py:174` | `except Exception as e:  # noqa: BLE001 - handle corrupted session file loading` |
| `src/shared/python/ai/gui/session_manager.py:200` | `except Exception as e:  # noqa: BLE001 - handle disk or serialization failure` |
| `src/shared/python/ai/gui/settings_dialog.py:267` | `with contextlib.suppress(TypeError):` |
| `src/shared/python/ai/gui/settings_dialog.py:327` | `with contextlib.suppress(TypeError):` |
| `src/shared/python/ai/mcp/client.py:238` | `except Exception:` |
| `src/shared/python/ai/mcp/mcp_chat_integration.py:106` | `except Exception as exc:  # noqa: BLE001 — config errors must not crash the UI` |
| `src/shared/python/ai/mcp/mcp_chat_integration.py:198` | `except Exception as exc:  # noqa: BLE001 — pool startup errors must not crash UI` |
| `src/shared/python/ai/mcp/mcp_chat_integration.py:218` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/mcp/mcp_chat_integration.py:275` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ai/mcp/notebooklm_server.py:344` | `except Exception as exc:  # noqa: BLE001 — JSON-RPC error envelope` |
| `src/shared/python/ai/mcp/pool.py:121` | `except Exception:` |
| `src/shared/python/ai/mcp/pool.py:129` | `except Exception:` |
| `src/shared/python/ai/mcp/pool.py:137` | `except Exception:` |
| `src/shared/python/ai/mcp/pool.py:155` | `except Exception:` |
| `src/shared/python/ai/mcp/pool.py:171` | `except Exception:` |
| `src/shared/python/ai/mcp/widgets/integrations_health_dashboard_widget.py:145` | `except Exception as exc:  # noqa: BLE001 — dashboard must not crash host` |
| `src/shared/python/ai/peer_review/_llm.py:239` | `except Exception as exc:  # noqa: BLE001 — provider boundary catch` |
| `src/shared/python/ai/peer_review/builtin/_common.py:40` | `except Exception as exc:  # noqa: BLE001 — boundary catch is intentional` |
| `src/shared/python/ai/peer_review/registry.py:56` | `except Exception as exc:  # noqa: BLE001 — degrade to stub on any wiring error` |
| `src/shared/python/ai/skills/runner.py:162` | `except Exception as exc:  # noqa: BLE001 — boundary catch is intentional` |
| `src/shared/python/ai/tool_bridge.py:193` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ai/tools/agent_control.py:186` | `except Exception as e:` |
| `src/shared/python/ai/tools/agent_control.py:226` | `except Exception as e:` |
| `src/shared/python/ai/tools/cli_tools.py:102` | `except Exception as e:  # noqa: BLE001 - catch unexpected subprocess errors` |
| `src/shared/python/ai/tools/cli_tools.py:380` | `except Exception:  # noqa: BLE001 - defensively reject command on token parsing failure` |
| `src/shared/python/ai/tools/codemap_tools.py:220` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/anthropometrics/__init__.py:59` | `except Exception:  # pragma: no cover - PyQt6 missing or unloadable  # noqa: BLE001` |
| `src/shared/python/anthropometrics/__init__.py:66` | `except Exception:  # pragma: no cover - PyQt6 missing or unloadable  # noqa: BLE001` |
| `src/shared/python/app_state/_diagnostic.py:92` | `except Exception as exc:  # noqa: BLE001 — intentional catch-all per spec` |
| `src/shared/python/biomech/exercise_registry.py:32` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/biomechanics/fsp_telemetry.py:56` | `except Exception as exc:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/shared/python/body_part_viz/renderers/matplotlib_renderer.py:179` | `with contextlib.suppress(ValueError, NotImplementedError):` |
| `src/shared/python/body_part_viz/renderers/pyqtgl_renderer.py:241` | `with contextlib.suppress(Exception):  # pragma: no cover - defensive teardown` |
| `src/shared/python/body_part_viz/shapes/_mesh_io.py:113` | `except Exception as exc:  # noqa: BLE001 — trimesh raises diverse types` |
| `src/shared/python/calc_backend/health.py:63` | `except Exception as e:` |
| `src/shared/python/calc_backend/health.py:99` | `except Exception as e:` |
| `src/shared/python/calc_backend/health.py:143` | `except Exception as e:` |
| `src/shared/python/calc_backend/health.py:195` | `except Exception as e:` |
| `src/shared/python/calc_backend/routers/pressure_drop_v2.py:128` | `except Exception as exc:` |
| `src/shared/python/calc_backend/routers/symbolic_solver.py:163` | `except Exception as e:  # noqa: BLE001 - user-facing error message` |
| `src/shared/python/calc_backend/routers/symbolic_solver.py:188` | `except Exception as e:  # noqa: BLE001 - user-facing error message` |
| `src/shared/python/calc_backend/routers/symbolic_solver.py:210` | `except Exception as e:  # noqa: BLE001 - user-facing error message` |
| `src/shared/python/chat/_qt/ai_dropdowns.py:138` | `except Exception:  # noqa: BLE001 - any adapter failure → empty list` |
| `src/shared/python/chat/_qt/ai_dropdowns.py:166` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/chat/_qt/ai_dropdowns.py:222` | `except Exception:  # noqa: BLE001 - missing credentials are normal` |
| `src/shared/python/chat/_qt/history_sidebar.py:401` | `except Exception:` |
| `src/shared/python/chat/_qt/sessions.py:85` | `except Exception:  # noqa: BLE001 - host UI failures must not break logic` |
| `src/shared/python/chat/_qt/styling.py:26` | `except Exception:  # noqa: BLE001 - defensive: a misbehaving provider must not crash the widget` |
| `src/shared/python/chat/_quick_bar_theme.py:73` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/chat/_thinking_indicator.py:51` | `except Exception:  # noqa: BLE001 - misbehaving providers must not crash UI` |
| `src/shared/python/chat/router_factory.py:73` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/chat/router_factory.py:161` | `except Exception:` |
| `src/shared/python/chat/router_factory.py:166` | `with contextlib.suppress(` |
| `src/shared/python/chat/router_factory.py:203` | `except Exception:` |
| `src/shared/python/chat/router_factory.py:236` | `except Exception:` |
| `src/shared/python/chat/router_factory.py:272` | `except Exception:` |
| `src/shared/python/chat/router_factory.py:301` | `except Exception:` |
| `src/shared/python/chat/skills_manager.py:99` | `except Exception as e:  # noqa: BLE001 - skip unreadable or malformed skill files` |
| `src/shared/python/chat/voice_input_manager.py:86` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/chat/voice_input_manager.py:239` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/chat/voice_input_manager.py:254` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/chat/websocket_protocol.py:167` | `with contextlib.suppress(ConnectionError, TimeoutError, OSError):` |
| `src/shared/python/chat/websocket_protocol.py:208` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/chat/workspace_command_handler.py:46` | `except Exception:  # noqa: BLE001 - host adapter must not crash chat` |
| `src/shared/python/chat/workspace_command_handler.py:132` | `except Exception as exc:  # noqa: BLE001 - host adapter errors` |
| `src/shared/python/chat/workspace_command_handler.py:164` | `except Exception as exc:  # noqa: BLE001 - host adapter errors` |
| `src/shared/python/chat/workspace_command_handler.py:186` | `except Exception as exc:  # noqa: BLE001 - host adapter errors` |
| `src/shared/python/club_data/loader.py:615` | `with contextlib.suppress(ValueError, TypeError):` |
| `src/shared/python/config/model_source_providers.py:869` | `except Exception as exc:  # noqa: BLE001 — entry-point may raise anything` |
| `src/shared/python/config/model_source_providers.py:877` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/config/model_variant_grouping.py:350` | `except Exception:` |
| `src/shared/python/config/tools_vendor_authority.py:359` | `except Exception as exc:` |
| `src/shared/python/config/tools_vendor_authority.py:390` | `except Exception as exc:` |
| `src/shared/python/contracts.py:279` | `except Exception as exc:` |
| `src/shared/python/contracts.py:309` | `except Exception as exc:` |
| `src/shared/python/contracts.py:375` | `except Exception as exc:` |
| `src/shared/python/core/error_decorators.py:156` | `except exceptions as e:` |
| `src/shared/python/core/process_safety.py:6` | `* bare ''except Exception: pass''  →  :func:'narrow_catch'` |
| `src/shared/python/core/process_safety.py:254` | `Replaces the ''try / except Exception: ...'' anti-pattern with an` |
| `src/shared/python/core/process_safety.py:290` | `except exception_types:` |
| `src/shared/python/data_io/export.py:90` | `except Exception:` |
| `src/shared/python/data_io/export.py:151` | `except Exception as exc:  # noqa: BLE001  # preserve bool API for export failures` |
| `src/shared/python/data_io/export.py:329` | `except Exception as e:  # noqa: BLE001  # broad-catch intentional: any I/O error returns False` |
| `src/shared/python/data_io/export.py:386` | `except Exception as e:  # noqa: BLE001  # broad-catch intentional: any I/O error returns False` |
| `src/shared/python/diagnostics/_collector.py:77` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/diagnostics/_collector.py:85` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/diagnostics/_collector.py:96` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/diagnostics/_collector.py:98` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/diagnostics/_collector.py:106` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/diagnostics/_collector.py:128` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/engine_core/engine_probes.py:670` | `with contextlib.suppress(AttributeError):` |
| `src/shared/python/estimation/dime_dynamics_window.py:489` | `except Exception:` |
| `src/shared/python/estimation/dime_dynamics_window.py:575` | `except Exception as exc:` |
| `src/shared/python/estimation/dime_dynamics_window.py:939` | `except Exception as exc:` |
| `src/shared/python/estimation/dime_providers.py:251` | `except Exception:` |
| `src/shared/python/estimation/dime_providers.py:331` | `except Exception:` |
| `src/shared/python/estimation/dime_providers.py:412` | `except Exception:` |
| `src/shared/python/golf_simulator/adapters/gspro/codec.py:154` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/adapters/gspro/transport.py:91` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/adapters/gspro/transport.py:106` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/adapters/gspro/transport.py:139` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/adapters/gspro/transport.py:160` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/discovery.py:131` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/journal.py:255` | `except Exception:` |
| `src/shared/python/golf_simulator/journal.py:294` | `except Exception:` |
| `src/shared/python/golf_simulator/logging_redaction.py:66` | `except Exception:` |
| `src/shared/python/golf_simulator/remote_bridge.py:231` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/replay.py:204` | `except Exception as exc:` |
| `src/shared/python/golf_simulator/replay.py:227` | `except Exception as exc:` |
| `src/shared/python/gui_launcher/panel_popout_manager.py:457` | `except Exception:  # noqa: BLE001 - defensive shutdown` |
| `src/shared/python/gui_launcher/panel_popout_manager.py:466` | `with contextlib.suppress(TypeError, AttributeError):` |
| `src/shared/python/gui_launcher/panel_popout_manager.py:469` | `with contextlib.suppress(TypeError, AttributeError):` |
| `src/shared/python/gui_launcher/registry.py:363` | `except Exception:` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:189` | `except Exception as exc:  # noqa: BLE001 - this hook must not break launch` |
| `src/shared/python/gui_launcher/tools_sidebar_integration.py:470` | `except Exception:  # noqa: BLE001 - sidebar startup must stay optional` |
| `src/shared/python/gui_pkg/draggable_tabs.py:210` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/gui_pkg/draggable_tabs.py:256` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/gui_pkg/draggable_tabs.py:439` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/humanoid_character_builder/__main__.py:51` | `except Exception as e:` |
| `src/shared/python/humanoid_character_builder/__main__.py:63` | `except Exception as e:` |
| `src/shared/python/humanoid_character_builder/generators/_mesh_makehuman.py:714` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/import_aliases.py:78` | `except Exception:` |
| `src/shared/python/import_aliases.py:193` | `except Exception:` |
| `src/shared/python/launcher_embed/context.py:78` | `with contextlib.suppress(ValueError):` |
| `src/shared/python/launcher_embed/context.py:104` | `except Exception:  # noqa: BLE001 - subscribers must not break host` |
| `src/shared/python/model_generation/api/rest_api_assets.py:100` | `except Exception:` |
| `src/shared/python/model_generation/converters/mjcf_converter.py:329` | `except Exception as exc:  # pragma: no cover - fallback path` |
| `src/shared/python/model_generation/converters/urdf_parser.py:289` | `except Exception as exc:  # pragma: no cover - fallback path` |
| `src/shared/python/motion_matching/__main__.py:47` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/motion_matching/__main__.py:77` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/motion_matching/bounded_candidate_search.py:133` | `except Exception as exc:` |
| `src/shared/python/motion_matching/contact_identification.py:574` | `except Exception as exc:` |
| `src/shared/python/motion_matching/diagnostics/body_target_video.py:176` | `with contextlib.suppress(OSError):` |
| `src/shared/python/motion_matching/jobs/service.py:50` | `# Named worker/trust-boundary faults — never bare ''except Exception''.` |
| `src/shared/python/motion_matching/leaderboard.py:1003` | `except Exception as exc:  # noqa: BLE001 - never break the fit` |
| `src/shared/python/motion_matching/ledger.py:352` | `except Exception:` |
| `src/shared/python/motion_matching/ledger.py:463` | `except Exception as exc:` |
| `src/shared/python/motion_matching/loaders/excel.py:146` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/motion_matching/matching_strategy.py:669` | `except Exception:` |
| `src/shared/python/motion_matching/matching_strategy.py:675` | `except Exception:` |
| `src/shared/python/motion_matching/multi_engine_torque_allocator.py:929` | `except Exception:` |
| `src/shared/python/motion_matching/native_release_gate.py:131` | `except Exception as exc:` |
| `src/shared/python/motion_matching/parity_report.py:278` | `except Exception:` |
| `src/shared/python/motion_matching/parity_report.py:421` | `except Exception as exc:` |
| `src/shared/python/motion_matching/pinocchio_g2_g3.py:991` | `except Exception as exc:` |
| `src/shared/python/motion_matching/pipeline/plant.py:194` | `except Exception as exc:` |
| `src/shared/python/motion_matching/solver_status.py:98` | `except Exception:` |
| `src/shared/python/motion_matching/tour_capture_contract.py:695` | `except Exception as err:` |
| `src/shared/python/motion_matching/viewer_lifecycle.py:177` | `except Exception:` |
| `src/shared/python/motion_pipeline/matching/cmc.py:48` | `except Exception:  # pragma: no cover - fallback path  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/cmc.py:107` | `except Exception as exc:  # pragma: no cover - safety  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/cmc.py:209` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:37` | `except Exception:  # pragma: no cover - fallback path  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:304` | `except Exception as exc:  # pragma: no cover` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:479` | `except Exception:` |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:492` | `except Exception as exc:` |
| `src/shared/python/motion_pipeline/matching/torque_mujoco.py:37` | `except Exception:  # pragma: no cover  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/torque_mujoco.py:167` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/matching/torque_mujoco.py:295` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/orchestrator.py:363` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/orchestrator.py:391` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/orchestrator.py:420` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/orchestrator.py:474` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/orchestrator.py:776` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/preprocessing/apply.py:39` | `with contextlib.suppress(ValueError):` |
| `src/shared/python/motion_pipeline/preprocessing/apply.py:48` | `with contextlib.suppress(ValueError):` |
| `src/shared/python/motion_pipeline/sources/bvh_adapter.py:105` | `except Exception:  # pragma: no cover - parser disagreement  # noqa: BLE001` |
| `src/shared/python/motion_pipeline/sources/opencap_download.py:236` | `except Exception as exc:` |
| `src/shared/python/motion_pipeline/sources/registry.py:58` | `except Exception:  # noqa: BLE001 - faulty adapter must not block others` |
| `src/shared/python/motion_pipeline/sources/trc_adapter.py:162` | `except Exception:  # noqa: BLE001 - fall back to Python parser on any Rust failure  # pragma: no cover - Rust parser disagreement` |
| `src/shared/python/neural_motion/inference/orchestration.py:164` | `except Exception as err:` |
| `src/shared/python/neural_motion/turnover/reproduce.py:237` | `except Exception as exc:` |
| `src/shared/python/neural_motion/turnover/reproduce.py:299` | `except Exception as exc:` |
| `src/shared/python/pendulum_simulator/gui/controls_widget.py:546` | `with contextlib.suppress(ValueError):` |
| `src/shared/python/pendulum_simulator/gui/controls_widget.py:551` | `with contextlib.suppress(ValueError):` |
| `src/shared/python/pendulum_simulator/gui/optimization_widget.py:296` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/perturbation/analyzer_base.py:216` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/perturbation/analyzer_base.py:348` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/perturbation/articulated_mujoco_trial_adapter.py:279` | `except Exception as error:  # noqa: BLE001 - normalize optional C-extension error` |
| `src/shared/python/physics/flight_models.py:604` | `except Exception as error:` |
| `src/shared/python/physics/impact_interval_handoff.py:489` | `except Exception:` |
| `src/shared/python/plot_style/registry.py:70` | `except Exception:  # pragma: no cover` |
| `src/shared/python/plot_style/renderers/matplotlib.py:390` | `with contextlib.suppress(ValueError, NotImplementedError):` |
| `src/shared/python/plot_style/renderers/pyqtgl.py:441` | `with contextlib.suppress(Exception):  # pragma: no cover` |
| `src/shared/python/plotting/mpl_canvas.py:142` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/shared/python/pose_interchange/services/pinocchio.py:94` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/pose_interchange/services/pinocchio.py:133` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/pose_interchange/services/simscape.py:116` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/realtime/api.py:150` | `except Exception:  # pragma: no cover - defensive` |
| `src/shared/python/realtime/api.py:246` | `except Exception:` |
| `src/shared/python/realtime/api.py:299` | `except Exception:` |
| `src/shared/python/realtime/transport_file.py:216` | `except Exception:  # pragma: no cover - defensive` |
| `src/shared/python/realtime/transport_file.py:240` | `except Exception:  # pragma: no cover - callback isolation` |
| `src/shared/python/realtime/ws_pubsub.py:60` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/realtime/ws_pubsub.py:205` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/realtime/ws_pubsub.py:218` | `with contextlib.suppress(Exception):` |
| `src/shared/python/realtime/ws_pubsub.py:220` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:232` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:243` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/realtime/ws_pubsub.py:249` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:268` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:303` | `except Exception as exc:` |
| `src/shared/python/realtime/ws_pubsub.py:337` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:359` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:364` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/realtime/ws_pubsub.py:375` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:415` | `except Exception:` |
| `src/shared/python/realtime/ws_pubsub.py:435` | `except Exception:` |
| `src/shared/python/reporting/_agentic_summary.py:237` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/reporting/generator.py:37` | `except Exception as e:` |
| `src/shared/python/security/security_utils.py:49` | `except Exception as e:  # noqa: BLE001 — catch any resolve() failure` |
| `src/shared/python/security/subprocess_utils.py:476` | `with contextlib.suppress(psutil.NoSuchProcess):` |
| `src/shared/python/security/subprocess_utils.py:487` | `with contextlib.suppress(psutil.NoSuchProcess):` |
| `src/shared/python/shadow_tracker/fitting.py:241` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/shadow_tracker/fitting.py:440` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/shadow_tracker/fitting.py:481` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/sidekick/agent/action_service.py:29` | `:class:'ActionResult' (no bare ''except Exception'').` |
| `src/shared/python/sidekick/agent/feature_catalog.py:98` | `except Exception as exc:  # noqa: BLE001 - discovery sources may raise` |
| `src/shared/python/sidekick/agent/feature_discovery.py:66` | `except Exception:  # noqa: BLE001 - import-time errors are unbounded.` |
| `src/shared/python/sidekick/agent/feature_discovery.py:221` | `except Exception:  # noqa: BLE001 - skip any broken sibling.` |
| `src/shared/python/sidekick/latex_renderer.py:86` | `except Exception as exc:` |
| `src/shared/python/sidekick/latex_renderer.py:204` | `except Exception as exc:` |
| `src/shared/python/sidekick/symbolic_engine.py:89` | `except Exception as exc:` |
| `src/shared/python/sidekick/symbolic_engine.py:144` | `except Exception as exc:` |
| `src/shared/python/sidekick/symbolic_engine.py:184` | `except Exception as exc:` |
| `src/shared/python/sidekick/symbolic_engine.py:238` | `except Exception as exc:` |
| `src/shared/python/sidekick/symbolic_engine.py:269` | `except Exception as exc:` |
| `src/shared/python/sidekick/symbolic_engine.py:298` | `except Exception as exc:` |
| `src/shared/python/sidekick/tests/process_calculators/test_multi_param_analysis.py:88` | `except Exception as exc:  # pragma: no cover - exercised via Future.result` |
| `src/shared/python/sidekick/ui/tools_sidebar/api.py:66` | `except Exception as exc:  # noqa: BLE001 - host context is optional` |
| `src/shared/python/sidekick/ui/tools_sidebar/calculator_plotting.py:242` | `except Exception as exc:  # noqa: BLE001 - user-facing expression validation` |
| `src/shared/python/sidekick/ui/tools_sidebar/calculator_runtime.py:229` | `except Exception as exc:  # noqa: BLE001 - user-facing calculator errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/calculator_runtime.py:247` | `except Exception as exc:  # noqa: BLE001 - user-facing command errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/calculator_workspace.py:241` | `except Exception as exc:  # noqa: BLE001 - user-facing persistence errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/calculator_workspace.py:260` | `except Exception as exc:  # noqa: BLE001 - user-facing persistence errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/calculator_workspace.py:269` | `except Exception as exc:  # noqa: BLE001 - user-facing persistence errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings.py:271` | `except Exception:  # noqa: BLE001 - degrade to defaults on store error` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings.py:305` | `except Exception:  # noqa: BLE001 - never let lookup break Save` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings.py:327` | `except Exception:  # noqa: BLE001 - report failure to the user` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings.py:354` | `except Exception:  # noqa: BLE001 - surface backend failure to the user` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings.py:369` | `except Exception:  # noqa: BLE001 - deletion is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings_contract.py:124` | `except Exception:  # noqa: BLE001 - live apply is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings_contract.py:150` | `except Exception:  # noqa: BLE001 - a flaky backend must not break the UI` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_settings_contract.py:160` | `except Exception as exc:  # noqa: BLE001 - chat extras are optional` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:50` | `except Exception as exc:  # noqa: BLE001 - optional theme surface` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:61` | `except Exception as exc:  # noqa: BLE001 - optional theme surface` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:72` | `except Exception as exc:  # noqa: BLE001 - optional theme surface` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:154` | `except Exception as exc:  # noqa: BLE001 - optional plot dependency` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:236` | `except Exception as exc:  # noqa: BLE001 - optional chat dependency` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:240` | `with contextlib.suppress(Exception):` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:252` | `except Exception as exc:  # noqa: BLE001 - theme is optional at this layer` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:265` | `except Exception as exc:  # noqa: BLE001 - bridge is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:298` | `with contextlib.suppress(Exception):` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:380` | `except Exception as exc:  # noqa: BLE001 - font tweak is cosmetic only` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:419` | `except Exception as exc:  # noqa: BLE001 - sidebar-defined helper` |
| `src/shared/python/sidekick/ui/tools_sidebar/data_explorer_service.py:116` | `except Exception as exc:  # noqa: BLE001 - normalize preview failures` |
| `src/shared/python/sidekick/ui/tools_sidebar/data_processor_tab.py:39` | `except Exception as exc:  # noqa: BLE001 - optional runtime surface` |
| `src/shared/python/sidekick/ui/tools_sidebar/data_processor_tab.py:255` | `except Exception as exc:  # noqa: BLE001 - normalize workspace export failures` |
| `src/shared/python/sidekick/ui/tools_sidebar/design_tokens.py:177` | `except Exception:  # noqa: BLE001 - Sidekick must import without full install data` |
| `src/shared/python/sidekick/ui/tools_sidebar/design_tokens.py:185` | `except Exception:  # noqa: BLE001 - fall back to local defaults` |
| `src/shared/python/sidekick/ui/tools_sidebar/jupyter_tab/notebook_loader.py:97` | `except Exception as exc:  # noqa: BLE001 - nbformat raises many subtypes` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:83` | `except Exception as exc:  # noqa: BLE001 - close is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:169` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:195` | `except Exception as exc:  # noqa: BLE001 - terminate is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:207` | `except Exception as exc:  # noqa: BLE001 - resize is cosmetic` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:253` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:280` | `except Exception as exc:  # noqa: BLE001 - terminate is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:292` | `except Exception as exc:  # noqa: BLE001 - resize is cosmetic` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:342` | `except Exception as exc:  # noqa: BLE001 - reader thread guards` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:383` | `except Exception as exc:  # noqa: BLE001 - terminate is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:436` | `except Exception as exc:  # noqa: BLE001 - bottom of the stack` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:516` | `except Exception as e:` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:708` | `except Exception as exc:  # noqa: BLE001 - degrade to install hint` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:743` | `except Exception as exc:  # noqa: BLE001 - terminate is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:782` | `except Exception as exc:  # noqa: BLE001 - shell may exit` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:791` | `except Exception as exc:  # noqa: BLE001 - shell may exit` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:860` | `except Exception as exc:  # noqa: BLE001 - poll degrades gracefully` |
| `src/shared/python/sidekick/ui/tools_sidebar/python_repl_tab.py:78` | `with contextlib.suppress(SyntaxError):` |
| `src/shared/python/sidekick/ui/tools_sidebar/python_repl_tab.py:82` | `except Exception as exc:  # noqa: BLE001 - report compile errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/python_repl_tab.py:100` | `except Exception as exc:  # noqa: BLE001 - REPL reports user errors` |
| `src/shared/python/sidekick/ui/tools_sidebar/python_repl_tab.py:287` | `with contextlib.suppress(TypeError, RuntimeError):` |
| `src/shared/python/sidekick/ui/tools_sidebar/registry.py:198` | `with contextlib.suppress(ValueError):` |
| `src/shared/python/sidekick/ui/tools_sidebar/registry.py:215` | `except Exception:  # noqa: BLE001 - subscribers must not break notify` |
| `src/shared/python/sidekick/ui/tools_sidebar/registry.py:467` | `with contextlib.suppress(TypeError, ValueError):` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:76` | `except Exception as exc:  # noqa: BLE001 - per-tab fault isolation` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:99` | `except Exception as exc:  # noqa: BLE001 - registry may not be ready` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:123` | `except Exception:  # noqa: BLE001 - optional dependency` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:188` | `except Exception as exc:  # noqa: BLE001 - surface all errors via signal` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:220` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/sidekick/ui/tools_sidebar/reporting_tab.py:338` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/sidekick/ui/tools_sidebar/runtime_tab_settings.py:87` | `except Exception:  # noqa: BLE001 - never let lookup break Save` |
| `src/shared/python/sidekick/ui/tools_sidebar/runtime_tab_settings.py:308` | `except Exception:  # noqa: BLE001 - degrade to defaults on store error` |
| `src/shared/python/sidekick/ui/tools_sidebar/runtime_tab_settings.py:364` | `except Exception:  # noqa: BLE001 - report failure to the user` |
| `src/shared/python/sidekick/ui/tools_sidebar/runtime_tabs.py:130` | `except Exception:  # noqa: BLE001 - degrade to defaults on store error` |
| `src/shared/python/sidekick/ui/tools_sidebar/sidebar.py:294` | `except Exception as exc:  # noqa: BLE001 - cleanup is best-effort` |
| `src/shared/python/sidekick/ui/tools_sidebar/visibility_persistence.py:104` | `except Exception:` |
| `src/shared/python/sidekick/ui/tools_sidebar/workspace_tab.py:198` | `with contextlib.suppress(Exception):` |
| `src/shared/python/sidekick/utils/json_io.py:106` | `with contextlib.suppress(OSError):` |
| `src/shared/python/simulation_backends/exceptions.py:4` | `''except Exception'') and lets callers distinguish *"the backend name is wrong"*` |
| `src/shared/python/theme/sidekick_tokens.py:106` | `except Exception:  # noqa: BLE001 - optional launcher integration must not break` |
| `src/shared/python/tour_baselines/discovery.py:420` | `except Exception as e:` |
| `src/shared/python/training/errors.py:5` | `''except Exception'' (forbidden by the BLE001 ratchet — see CLAUDE.md).` |
| `src/shared/python/training/runtime/worker_main.py:334` | `with contextlib.suppress(AttributeError, OSError):` |
| `src/shared/python/ui/completion_vocab.py:125` | `except Exception:  # noqa: BLE001` |
| `src/shared/python/ui/dialogs/install_prompt.py:192` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ui/dialogs/install_prompt.py:409` | `except Exception as exc:  # noqa: BLE001` |
| `src/shared/python/ui/preferences_dialog.py:468` | `except Exception:` |
| `src/shared/python/ui/qt/process_worker.py:134` | `except Exception as e:  # noqa: BLE001` |
| `src/shared/python/ui/qt/widgets/document_reader.py:111` | `except Exception as e:` |
| `src/shared/python/ui/units.py:55` | `except Exception:` |
| `src/shared/python/ui/units.py:82` | `except Exception:` |
| `src/shared/python/visualization/fsp_renderer.py:245` | `except Exception as exc:  # pragma: no cover - viewport-specific  # noqa: BLE001` |
| `src/shared/python/workspace/estimation_workspace.py:355` | `except Exception as exc:` |
| `src/shared/python/workspace/necromatcher_authenticated_read.py:131` | `except Exception as error:` |
| `src/shared/python/workspace/necromatcher_authenticated_read.py:148` | `except Exception as error:` |
| `src/shared/python/workspace/necromatcher_golf.py:493` | `except Exception as exc:` |
| `src/shared/python/workspace/necromatcher_golf.py:499` | `except Exception as cleanup:` |
| `src/shared/python/workspace/necromatcher_impact_receipt.py:172` | `except Exception as exc:` |
| `src/shared/python/workspace/optimization_training_workspace.py:375` | `except Exception:` |
| `src/shared/python/workspace/project_store.py:645` | `with contextlib.suppress(OSError):` |
| `src/shared/python/workspace/results_workspace.py:526` | `except Exception:` |
| `src/shared/python/workspace/trajectory_handoff.py:282` | `except Exception as err:` |
| `src/shared/python/workspace/trajectory_handoff.py:296` | `except Exception as err:` |
| `src/shared/python/workspace/trajectory_handoff.py:326` | `except Exception as err:` |
| `src/shared/python/workspace/workflow_coordinator.py:300` | `except Exception as exc:` |
| `src/sim_run/mcp.py:116` | `except Exception as exc:` |
| `src/sim_run/mcp.py:269` | `except Exception as exc:  # noqa: BLE001 — JSON-RPC error envelope` |
| `src/sim_run/store.py:134` | `except Exception as exc:` |
| `src/tools/async_action.py:176` | `except Exception as exc:  # noqa: BLE001 - the worker must never crash the app` |
| `src/tools/ball_flight_gui/gui.py:485` | `except Exception as e:` |
| `src/tools/ball_flight_gui/gui.py:504` | `except Exception as e:` |
| `src/tools/ball_flight_gui/gui.py:607` | `except Exception:  # noqa: BLE001` |
| `src/tools/bunker_shot_gui/render_crosstier.py:509` | `with contextlib.suppress(ValueError):` |
| `src/tools/bunker_shot_gui/viewport_widgets.py:376` | `except Exception as error:  # noqa: BLE001 - viewport degradation, not a bug` |
| `src/tools/config_setup_wizard/__init__.py:11` | `with contextlib.suppress(ImportError, ValueError):` |
| `src/tools/config_setup_wizard/_embed_adapter.py:52` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/golf_environment/gui.py:328` | `except Exception:  # noqa: BLE001` |
| `src/tools/matched_swing_browser/__init__.py:26` | `with contextlib.suppress(ImportError):` |
| `src/tools/matched_swing_browser/_embed_adapter.py:47` | `except Exception:` |
| `src/tools/matched_swing_browser/gui.py:782` | `except Exception as exc:` |
| `src/tools/model_converter/mjcf_exporter.py:262` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/model_explorer/__init__.py:26` | `# registry on import. Wrapped in ''contextlib.suppress(ImportError)''` |
| `src/tools/model_explorer/__init__.py:30` | `with contextlib.suppress(ImportError):` |
| `src/tools/model_explorer/_embed_adapter.py:67` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/model_explorer/_embed_adapter.py:80` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/tools/model_explorer/results_playback_host.py:355` | `with contextlib.suppress(RuntimeError):` |
| `src/tools/pose_studio/controllers/engine_controller.py:219` | `except Exception:` |
| `src/tools/pose_subscriber_demo/_embed_adapter.py:61` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/pose_subscriber_demo/_embed_adapter.py:99` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/pose_subscriber_demo/gui.py:98` | `except Exception:` |
| `src/tools/pose_subscriber_demo/gui.py:114` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/putting_green_gui/gui.py:767` | `except Exception:  # noqa: BLE001 - registration is best-effort at import time` |
| `src/tools/shadow_tracker/_embed_adapter.py:57` | `except Exception:  # pragma: no cover - defensive cleanup` |
| `src/tools/shot_pattern_analysis/matched_gui.py:801` | `except Exception as exc:` |
| `src/tools/sidekick/__init__.py:13` | `in ''contextlib.suppress(ImportError)'' so headless contexts where` |
| `src/tools/sidekick/__init__.py:21` | `with contextlib.suppress(ImportError):` |
| `src/tools/sidekick/_embed_adapter.py:87` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/__init__.py:21` | `''contextlib.suppress(ImportError)'' so headless contexts where PyQt6` |
| `src/tools/starting_pose_matcher/__init__.py:53` | `with contextlib.suppress(ImportError):` |
| `src/tools/starting_pose_matcher/_embed_adapter.py:72` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/gui_main_widget.py:447` | `except Exception as exc:  # noqa: BLE001 - surface loader errors` |
| `src/tools/starting_pose_matcher/gui_main_widget.py:533` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_main_widget.py:989` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_main_widget.py:1119` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_main_widget.py:1127` | `except Exception:  # pragma: no cover - defensive  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_playback.py:419` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/gui_session_mixin.py:193` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_session_mixin.py:261` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_source_panel.py:376` | `except Exception as exc:  # noqa: BLE001 — surfaced as a Qt warning.` |
| `src/tools/starting_pose_matcher/gui_source_panel.py:399` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/gui_source_panel.py:430` | `except Exception as exc:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/live_view_controller.py:82` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:131` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:158` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:173` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:236` | `except Exception:  # pragma: no cover - optional dependency` |
| `src/tools/starting_pose_matcher/live_view_controller.py:242` | `except Exception:  # pragma: no cover - missing asset bundle` |
| `src/tools/starting_pose_matcher/live_view_controller.py:264` | `except Exception:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/live_view_controller.py:279` | `except Exception:  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/live_view_controller.py:310` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:350` | `except Exception:  # pragma: no cover - branch-dependent import  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/live_view_controller.py:444` | `except Exception:  # pragma: no cover - duck-typed slot  # noqa: BLE001` |
| `src/tools/starting_pose_matcher/live_view_controller.py:461` | `except Exception:  # pragma: no cover - duck-typed` |
| `src/tools/starting_pose_matcher/live_view_controller.py:600` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:624` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:760` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:767` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/starting_pose_matcher/live_view_controller.py:775` | `with contextlib.suppress(ValueError, AttributeError):` |
| `src/tools/starting_pose_matcher/widgets/joint_slider_panel.py:142` | `except Exception:  # noqa: BLE001 - provider errors shouldn't break GUI` |
| `src/tools/starting_pose_matcher/widgets/run_fit_button.py:64` | `except Exception as exc:  # noqa: BLE001 — surface any engine error` |
| `src/tools/starting_pose_matcher/widgets/save_fit_button.py:69` | `except Exception as exc:  # noqa: BLE001 — surface conversion failures` |
| `src/tools/swing_flight_pipeline/_embed_adapter.py:63` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/swing_flight_pipeline/gui.py:419` | `except Exception as e:` |
| `src/tools/terrain_engine/gui.py:211` | `except Exception:  # noqa: BLE001` |
| `src/tools/terrain_engine/gui.py:352` | `except Exception:  # noqa: BLE001` |
| `src/tools/tour_matching_viewer/__init__.py:17` | `with contextlib.suppress(ImportError):` |
| `src/tools/tour_matching_viewer/_embed_adapter.py:47` | `except Exception:` |
| `src/tools/tour_matching_viewer/force_inspection.py:194` | `except Exception as exc:` |
| `src/tools/tour_matching_viewer/gui.py:441` | `except Exception:` |
| `src/tools/training_controller/__init__.py:52` | `with contextlib.suppress(ImportError, ValueError):` |
| `src/tools/training_controller/_embed_adapter.py:63` | `except Exception:  # pragma: no cover - defensive` |
| `src/tools/training_controller/gui.py:821` | `except Exception as e:` |
| `src/unreal_integration/_mesh_parsers.py:254` | `except Exception as e:  # noqa: BLE001` |
| `src/unreal_integration/_streaming_protocol.py:142` | `with contextlib.suppress(OSError):` |
| `src/unreal_integration/mesh_loader.py:772` | `except Exception as e:  # noqa: BLE001` |
### Unseeded Rng Candidate — 36 Matches

| Source | Matched Source Text |
|---|---|
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/wiffle_data_loader.py:458` | `] + np.random.normal(  # noqa: E501` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/wiffle_data_loader.py:463` | `] + np.random.normal(  # noqa: E501` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/wiffle_data_loader.py:468` | `] + np.random.normal(  # noqa: E501` |
| `src/engines/physics_engines/mujoco/docker/example_humanoid.py:31` | `action = np.random.uniform(` |
| `src/engines/physics_engines/mujoco/docker/verify_dm_control.py:33` | `rng = np.random.default_rng()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/advanced_kinematics.py:592` | `q[qpos_addr] = np.random.uniform(q_min, q_max)` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_advanced_robotics.py:73` | `rng = np.random.default_rng()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_advanced_robotics.py:247` | `rng = np.random.default_rng()` |
| `src/engines/physics_engines/mujoco/python/native_activation_manifold.py:266` | `np.asarray(np.random.default_rng().normal(size=self.ndx), dtype=np.float64)` |
| `src/engines/physics_engines/mujoco/python/native_manifold_box_fddp.py:133` | `return self.integrate(self.zero(), np.random.default_rng().normal(size=16))` |
| `src/engines/physics_engines/pinocchio/python/motion_matching/recovery_harness.py:78` | `(''np.random.default_rng()'' with OS entropy).` |
| `src/learning/imitation/_mlp.py:62` | `else np.random.randn(fan_in, hidden_dim) * std` |
| `src/learning/imitation/_mlp.py:68` | `else np.random.randn(fan_in, hidden_dim) * 0.01` |
| `src/learning/imitation/_mlp.py:82` | `else np.random.randn(fan_in, output_dim) * std` |
| `src/learning/imitation/_mlp.py:88` | `else np.random.randn(fan_in, output_dim) * 0.01` |
| `src/learning/imitation/dataset.py:352` | `rng = np.random.default_rng()` |
| `src/learning/imitation/dataset.py:441` | `rng = np.random.default_rng()` |
| `src/learning/rl/base_env.py:288` | `self._np_random = np.random.default_rng()` |
| `src/learning/rl/base_env.py:326` | `self._np_random = np.random.default_rng()` |
| `src/learning/rl/humanoid_envs.py:120` | `q = q + self.np_random.normal(` |
| `src/learning/rl/humanoid_envs.py:130` | `qd = qd + self.np_random.normal(` |
| `src/learning/rl/humanoid_envs.py:219` | `q_noise = self.np_random.normal(0, noise_scale, q.shape)` |
| `src/learning/rl/humanoid_envs.py:301` | `if self._perturbation_force > 0 and self.np_random.random() < 0.01:` |
| `src/learning/rl/humanoid_envs.py:302` | `force = self.np_random.uniform(` |
| `src/learning/rl/manipulation_envs.py:294` | `self._object_pos = self._object_pos + self.np_random.uniform(` |
| `src/learning/rl/manipulation_envs.py:297` | `self._target_pos = self._target_pos + self.np_random.uniform(` |
| `src/research/differentiable/engine.py:681` | `noise = np.random.randn(*controls.shape) * sigma` |
| `src/research/differentiable/engine.py:696` | `noise = np.random.randn(*controls.shape) * sigma` |
| `src/research/neural_policy/lora_adapter.py:31` | `gen = rng if rng is not None else np.random.default_rng()` |
| `src/robotics/planning/motion/planner_base.py:174` | `self._rng = np.random.default_rng()` |
| `src/shared/python/biomechanics/myosuite_adapter.py:99` | `self.q = np.random.uniform(-np.pi / 4, np.pi / 4)  # Random init` |
| `src/shared/python/sidekick/tests/lab/bio/test_c3d_edge_cases.py:201` | `"points": np.random.rand(4, 1, 50),` |
| `src/shared/python/sidekick/tests/lab/bio/test_c3d_edge_cases.py:231` | `"points": np.random.rand(4, 1, n_frames),` |
| `src/shared/python/sidekick/tests/lab/bio/test_c3d_edge_cases.py:232` | `"analogs": np.random.rand(1, n_analog, n_frames * analog_ratio),` |
| `src/shared/python/sidekick/tests/lab/bio/test_c3d_reader_fixed.py:50` | `"points": np.random.rand(4, 2, 100),  # 4x2x100 array` |
| `src/shared/python/sidekick/tests/lab/bio/test_c3d_reader_fixed.py:51` | `"analogs": np.random.rand(1, 2, 100),  # 1x2x100 array` |
### Resource / Teardown Candidate — 226 Matches

| Source | Matched Source Text |
|---|---|
| `scripts/ci/check_error_handling_ratchet.py:9` | `* raw ''subprocess.Popen('' — should use` |
| `scripts/ci/check_error_handling_ratchet.py:193` | `"  - Replace raw 'subprocess.Popen(...)' with 'managed_popen(...)'"` |
| `scripts/ci/shared_buildkit.py:149` | `time.sleep(0.1)` |
| `scripts/diagnose_mocap_camera_rig.py:120` | `time.sleep(SETTLE_SECONDS)` |
| `scripts/populate_refactor_issues.py:88` | `time.sleep(1.0)  # Rate limiting` |
| `scripts/render_msk_club.py:225` | `time.sleep(3.0)` |
| `scripts/render_msk_club.py:269` | `time.sleep(SETTLE_S)` |
| `scripts/render_osim_ik_states.py:66` | `time.sleep(3.0)` |
| `scripts/render_osim_ik_states.py:68` | `time.sleep(SETTLE_S)` |
| `scripts/render_osim_ik_states.py:112` | `time.sleep(SETTLE_S)` |
| `src/api/local_server.py:1068` | `# Scroll effect delay removed: time.sleep() blocks async/GUI contexts` |
| `src/deployment/realtime/controller.py:493` | `time.sleep(sleep_time)` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_video_export.py:106` | `with subprocess.Popen(` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_tab.py:566` | `btn.deleteLater()` |
| `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_tab.py:832` | `self._color_channel_editor.deleteLater()` |
| `src/engines/physics_engines/drake/python/src/drake_ui_mixin.py:657` | `widget.deleteLater()` |
| `src/engines/physics_engines/drake/python/src/pose_editor_tab.py:602` | `widget.deleteLater()` |
| `src/engines/physics_engines/drake/python/src/pose_editor_tab.py:609` | `item.widget().deleteLater()  # type: ignore[union-attr]` |
| `src/engines/physics_engines/mujoco/docker/gui/golf_gui_docker.py:33` | `process: subprocess.Popen` |
| `src/engines/physics_engines/mujoco/docker/gui/golf_gui_docker.py:64` | `process: subprocess.Popen (set during run)` |
| `src/engines/physics_engines/mujoco/docker/gui/golf_gui_docker.py:352` | `host.process = subprocess.Popen(` |
| `src/engines/physics_engines/mujoco/python/golf_suite_launcher.py:98` | `subprocess.Popen(  # noqa: S603` |
| `src/engines/physics_engines/mujoco/python/golf_suite_launcher.py:166` | `subprocess.Popen(docker_cmd, cwd=str(self.repo_root))` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/__main__.py:237` | `group.deleteLater()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/grip_modelling_tab.py:351` | `widget.deleteLater()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/grip_modelling_tab.py:563` | `widget.deleteLater()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/actuator_controls_mixin.py:45` | `widget.deleteLater()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/actuator_controls_mixin.py:51` | `self._simplified_notice.deleteLater()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/kinematic_controls_mixin.py:28` | `widget.deleteLater()` |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/plotting_tab.py:239` | `self.current_plot_canvas.deleteLater()` |
| `src/engines/physics_engines/opensim/python/_msk_lift_render_worker.py:140` | `time.sleep(SETTLE_S)` |
| `src/engines/physics_engines/opensim/python/_msk_lift_render_worker.py:216` | `time.sleep(FRAME_SETTLE_S)` |
| `src/engines/physics_engines/opensim/python/motion_matching/viz/native.py:94` | `_time.sleep(dt)` |
| `src/engines/physics_engines/pinocchio/python/dtack/viz/geppetto_viewer.py:163` | `time.sleep(sleep_time)` |
| `src/engines/physics_engines/pinocchio/python/motion_training/motion_visualizer.py:421` | `time.sleep(target_dt - elapsed)` |
| `src/engines/physics_engines/pinocchio/python/native_candidate_viewer.py:368` | `time.sleep(0.5)` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/coppelia_bridge.py:102` | `time.sleep(0.5)` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/coppelia_bridge.py:144` | `time.sleep(0.02)  # ~50 Hz update` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui_ui_setup.py:339` | `widget.deleteLater()` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pinocchio_visualization_mixin.py:477` | `widget.deleteLater()` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pose_editor_tab.py:593` | `widget.deleteLater()` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pose_editor_tab.py:600` | `item.widget().deleteLater()  # type: ignore[union-attr]` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/ui/simulation_mixin.py:152` | `widget.deleteLater()` |
| `src/engines/physics_engines/pinocchio/python/pinocchio_golf/ui/simulation_mixin.py:377` | `item.widget().deleteLater()` |
| `src/launchers/_settings_auxiliary_tabs.py:481` | `widget.deleteLater()` |
| `src/launchers/adapters/swing_objective_lab_embed.py:76` | `widget.deleteLater()` |
| `src/launchers/docker_manager.py:148` | `self._process: subprocess.Popen[str] / None = None` |
| `src/launchers/docker_manager.py:151` | `def _process_has_exited(self, process: subprocess.Popen[str]) -> bool:` |
| `src/launchers/docker_manager.py:160` | `def _wait_after_cancel(self, process: subprocess.Popen[str]) -> bool:` |
| `src/launchers/docker_manager.py:168` | `def _cancel_process(self, process: subprocess.Popen[str]) -> None:` |
| `src/launchers/docker_manager.py:202` | `self, process: subprocess.Popen[str]` |
| `src/launchers/docker_manager.py:241` | `process: subprocess.Popen[str],` |
| `src/launchers/docker_manager.py:259` | `def _terminate_timed_out_build(self, process: subprocess.Popen[str]) -> None:` |
| `src/launchers/docker_manager.py:554` | `) -> subprocess.Popen[bytes] / None:` |
| `src/launchers/docker_manager.py:596` | `process = subprocess.Popen(` |
| `src/launchers/docker_manager.py:604` | `process = subprocess.Popen(` |
| `src/launchers/document_proxy.py:38` | `subprocess.Popen(["open", str(file_path)])  # noqa: S603, S607` |
| `src/launchers/document_proxy.py:40` | `subprocess.Popen(["xdg-open", str(file_path)])  # noqa: S603, S607` |
| `src/launchers/embedded_host.py:496` | `record.widget.deleteLater()` |
| `src/launchers/embedded_host.py:687` | `record.window.deleteLater()` |
| `src/launchers/embedded_host.py:799` | `record.dock.deleteLater()` |
| `src/launchers/embedded_host.py:957` | `pop_record.window.deleteLater()` |
| `src/launchers/exercise_dashboard.py:149` | `self._current_widget.deleteLater()` |
| `src/launchers/launcher_dialogs.py:680` | `worker.deleteLater()` |
| `src/launchers/launcher_layout_manager.py:311` | `widget.deleteLater()` |
| `src/launchers/launcher_layout_manager.py:573` | `c.deleteLater()` |
| `src/launchers/launcher_layout_manager.py:636` | `self._empty_state_label.deleteLater()` |
| `src/launchers/launcher_layout_manager.py:661` | `widget.deleteLater()` |
| `src/launchers/launcher_model_handlers.py:785` | `subprocess.Popen(["open", str(file_path)])  # noqa: S603, S607` |
| `src/launchers/launcher_model_handlers.py:787` | `subprocess.Popen(["xdg-open", str(file_path)])  # noqa: S603, S607` |
| `src/launchers/launcher_process_manager.py:79` | `def _assign_to_job(proc: subprocess.Popen[bytes]) -> None:` |
| `src/launchers/launcher_process_manager.py:103` | `def _assign_to_job(proc: subprocess.Popen[bytes]) -> None:` |
| `src/launchers/launcher_process_manager.py:159` | `A command string suitable for ''subprocess.Popen'' with` |
| `src/launchers/launcher_process_manager.py:537` | `self, slot_name: str, process: subprocess.Popen[bytes]` |
| `src/launchers/launcher_process_manager.py:561` | `process: subprocess.Popen[bytes],` |
| `src/launchers/launcher_process_manager.py:607` | `process: subprocess.Popen[bytes],` |
| `src/launchers/launcher_process_manager.py:639` | `process: subprocess.Popen[bytes],` |
| `src/launchers/launcher_process_manager.py:645` | `def attach_process(self, name: str, process: subprocess.Popen[bytes]) -> None:` |
| `src/launchers/launcher_process_manager.py:668` | `process: subprocess.Popen[bytes],` |
| `src/launchers/launcher_process_manager.py:680` | `self, name: str, process: subprocess.Popen[bytes], managed_id: str / None = None` |
| `src/launchers/launcher_process_manager.py:719` | `) -> subprocess.Popen[bytes] / None:` |
| `src/launchers/launcher_process_manager.py:760` | `) -> subprocess.Popen[bytes] / None:` |
| `src/launchers/launcher_process_manager.py:778` | `process = subprocess.Popen(` |
| `src/launchers/launcher_process_manager.py:831` | `) -> subprocess.Popen[bytes] / None:` |
| `src/launchers/launcher_process_manager.py:887` | `) -> subprocess.Popen[bytes] / None:` |
| `src/launchers/launcher_process_manager.py:956` | `process = subprocess.Popen(` |
| `src/launchers/launcher_process_manager.py:961` | `process = subprocess.Popen(cmd)` |
| `src/launchers/launcher_process_manager.py:1185` | `subprocess.Popen(` |
| `src/launchers/launcher_ui_setup.py:497` | `# which deleteLater()s the underlying C++ object (#6902). Null the` |
| `src/launchers/launcher_ui_setup.py:513` | `Library (which ''deleteLater()''s the widget) cannot leave a dangling` |
| `src/launchers/model_card.py:832` | `w.deleteLater()` |
| `src/launchers/settings_runtime.py:521` | `subprocess.Popen(` |
| `src/launchers/upstream_drift_launcher.py:585` | `# Hide before deleteLater() so widgets that stop` |
| `src/launchers/upstream_drift_launcher.py:589` | `widget.deleteLater()` |
| `src/launchers/upstream_drift_launcher.py:1118` | `overlay.deleteLater()` |
| `src/launchers/upstream_drift_launcher.py:1141` | `self.cleanup_timer.deleteLater()` |
| `src/launchers/workspace_navigation.py:373` | `widget.deleteLater()` |
| `src/motion_capture/freemocap_ingest/launcher.py:213` | `process = subprocess.Popen(` |
| `src/motion_capture/rig/session.py:274` | `time.sleep(self.tuning.settle_s)` |
| `src/motion_capture/rig/sources.py:125` | `time.sleep(period_ns / 1e9)` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:78` | `self._process: subprocess.Popen / None = None` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:258` | `process: subprocess.Popen / None = None` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:276` | `process = subprocess.Popen(` |
| `src/shared/python/ai/adapters/bitnet_adapter.py:340` | `def _terminate(process: subprocess.Popen / None) -> None:` |
| `src/shared/python/ai/adapters/github_cli_provider.py:261` | `self._active_proc: subprocess.Popen[str] / None = None` |
| `src/shared/python/ai/adapters/github_cli_provider.py:418` | `proc = subprocess.Popen(  # noqa: S603` |
| `src/shared/python/ai/gui/_message_display.py:105` | `widget.deleteLater()` |
| `src/shared/python/ai/gui/assistant/panel.py:131` | `widget.deleteLater()` |
| `src/shared/python/ai/gui/assistant/panel.py:685` | `widget.deleteLater()` |
| `src/shared/python/ai/tools/agent_control.py:170` | `process = subprocess.Popen(` |
| `src/shared/python/ai/tools/cli_tools.py:192` | `def run_in_background(self, prompt: str) -> subprocess.Popen:` |
| `src/shared/python/ai/tools/cli_tools.py:204` | `return subprocess.Popen(` |
| `src/shared/python/chat/_chat_dock_widget_qt.py:400` | `self._socket.deleteLater()` |
| `src/shared/python/chat/_chat_dock_widget_qt.py:572` | `w.deleteLater()` |
| `src/shared/python/chat/_chat_dock_widget_qt.py:848` | `w.deleteLater()` |
| `src/shared/python/chat/_qt/messaging.py:318` | `w.deleteLater()` |
| `src/shared/python/chat/_qt/queue_panel.py:142` | `row_widget.deleteLater()` |
| `src/shared/python/chat/quick_bar.py:257` | `self._socket.deleteLater()` |
| `src/shared/python/chat/tests/test_chat.py:370` | `def deleteLater(self) -> None:` |
| `src/shared/python/chat/tests/test_chat.py:443` | `def deleteLater(self) -> None:` |
| `src/shared/python/core/error_decorators.py:163` | `time.sleep(delay)` |
| `src/shared/python/core/process_safety.py:7` | `* ''subprocess.Popen'' without cleanup  →  :func:'managed_popen'` |
| `src/shared/python/core/process_safety.py:74` | `) -> Iterator[subprocess.Popen[Any]]:` |
| `src/shared/python/core/process_safety.py:93` | `**popen_kwargs: Forwarded to :class:'subprocess.Popen'. ''shell''` |
| `src/shared/python/core/process_safety.py:97` | `The live :class:'subprocess.Popen' instance.` |
| `src/shared/python/core/process_safety.py:119` | `proc = subprocess.Popen(args_list, **popen_kwargs)` |
| `src/shared/python/core/process_safety.py:142` | `proc: subprocess.Popen[Any],` |
| `src/shared/python/core/process_safety.py:159` | `def _cleanup_process(proc: subprocess.Popen[Any], *, kill_timeout: float) -> None:` |
| `src/shared/python/gui_launcher/launcher.py:179` | `self._process: subprocess.Popen / None = None` |
| `src/shared/python/gui_launcher/launcher.py:181` | `def _set_process(self, process: subprocess.Popen) -> None:` |
| `src/shared/python/gui_launcher/launcher_web.py:94` | `time.sleep(poll_interval)` |
| `src/shared/python/gui_launcher/launcher_web.py:118` | `process_started: Callable[[subprocess.Popen], None] / None = None,` |
| `src/shared/python/gui_launcher/launcher_web.py:150` | `process = subprocess.Popen(` |
| `src/shared/python/gui_launcher/launcher_web.py:169` | `def _reap_child(process: subprocess.Popen) -> int:` |
| `src/shared/python/gui_pkg/draggable_tabs.py:291` | `widget.deleteLater()` |
| `src/shared/python/gui_pkg/draggable_tabs.py:467` | `detached_window._view_menu.deleteLater()` |
| `src/shared/python/gui_pkg/draggable_tabs.py:734` | `self.widget.main_window.deleteLater()` |
| `src/shared/python/gui_pkg/draggable_tabs.py:735` | `self.widget.deleteLater()` |
| `src/shared/python/humanoid_character_builder/interfaces/api.py:311` | `time.sleep(dt - elapsed)` |
| `src/shared/python/humanoid_character_builder/interfaces/preview.py:72` | `time.sleep(dt - elapsed)` |
| `src/shared/python/model_generation/library/_rate_limiter.py:154` | `time.sleep(wait_time)` |
| `src/shared/python/model_generation/library/_rate_limiter.py:172` | `time.sleep(wait_time)` |
| `src/shared/python/model_generation/library/repository.py:361` | `time.sleep(wait)` |
| `src/shared/python/model_generation/library/repository.py:375` | `time.sleep(wait)` |
| `src/shared/python/motion_matching/engine_init_profiler.py:382` | `time.sleep(0.001)  # 1 ms simulated I/O` |
| `src/shared/python/motion_matching/engine_init_profiler.py:429` | `time.sleep(0.05 if not lazy_load else 0.01)` |
| `src/shared/python/motion_matching/engine_init_profiler.py:438` | `executor.submit(lambda: time.sleep(0.02)) for _ in range(parallel_tasks)` |
| `src/shared/python/motion_matching/engine_init_profiler.py:443` | `time.sleep(0.02)` |
| `src/shared/python/motion_matching/engine_init_profiler.py:449` | `time.sleep(0.01)` |
| `src/shared/python/motion_matching/jobs/io_atomic.py:34` | `time.sleep(_SHARING_RETRY_DELAYS_S[attempt])` |
| `src/shared/python/motion_matching/viewer_lifecycle.py:64` | `time.sleep(interval_s)` |
| `src/shared/python/motion_matching/viewer_lifecycle.py:77` | `self._owned_processes: dict[int, subprocess.Popen[str]] = {}` |
| `src/shared/python/motion_matching/viewer_lifecycle.py:135` | `proc = subprocess.Popen(` |
| `src/shared/python/motion_matching/viewer_lifecycle.py:168` | `proc: subprocess.Popen[str],` |
| `src/shared/python/motion_matching/visualization/simulation_viewer.py:191` | `time.sleep(sleep_time)` |
| `src/shared/python/motion_matching/visualization/simulation_viewer.py:251` | `time.sleep(sleep_time)` |
| `src/shared/python/pendulum_simulator/gui/toolstrip_widget.py:479` | `chk.deleteLater()` |
| `src/shared/python/pendulum_simulator/gui/toolstrip_widget.py:1015` | `chk.deleteLater()` |
| `src/shared/python/pendulum_simulator/gui/toolstrip_widget.py:1040` | `w.deleteLater()` |
| `src/shared/python/pendulum_simulator/gui/torque_history_widget.py:191` | `pw.deleteLater()` |
| `src/shared/python/pose_editor/widgets.py:674` | `widget.deleteLater()` |
| `src/shared/python/realtime/ws_pubsub.py:280` | `time.sleep(0.05)` |
| `src/shared/python/security/secure_subprocess.py:233` | `) -> subprocess.Popen:` |
| `src/shared/python/security/secure_subprocess.py:299` | `return subprocess.Popen(validated_cmd, cwd=cwd, **kwargs)` |
| `src/shared/python/security/subprocess_utils.py:150` | `self.processes: dict[str, subprocess.Popen] = {}` |
| `src/shared/python/security/subprocess_utils.py:389` | `def run_async(self, cmd: list[str]) -> subprocess.Popen / None:` |
| `src/shared/python/security/subprocess_utils.py:452` | `time.sleep(delay)` |
| `src/shared/python/sidekick/notes_tab.py:335` | `widget.deleteLater()` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:406` | `dock.deleteLater()` |
| `src/shared/python/sidekick/ui/tools_sidebar/chat_tab.py:445` | `old_widget.deleteLater()` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:312` | `self._proc: subprocess.Popen[bytes] / None = None` |
| `src/shared/python/sidekick/ui/tools_sidebar/os_terminal.py:319` | `self._proc = subprocess.Popen(  # noqa: S603 - command is caller-controlled` |
| `src/shared/python/sidekick/ui/tools_sidebar/python_repl_tab.py:272` | `worker.deleteLater()` |
| `src/shared/python/sidekick/ui/tools_sidebar/shell_discovery.py:32` | `command: Argument vector passed to :func:'subprocess.Popen'` |
| `src/shared/python/sidekick/ui/tools_sidebar/tab_collection.py:162` | `target.deleteLater()` |
| `src/shared/python/sidekick/ui/tools_sidebar/tab_collection.py:203` | `old_widget.deleteLater()` |
| `src/shared/python/sidekick/ui/tools_sidebar/workspace_tab.py:197` | `def deleteLater(self) -> None:` |
| `src/shared/python/sidekick/ui/tools_sidebar/workspace_tab.py:200` | `super().deleteLater()` |
| `src/shared/python/sidekick/ui/widgets/unit_converter_widget.py:525` | `w.deleteLater()` |
| `src/shared/python/sidekick/ui/widgets/unit_converter_widget.py:532` | `cw.deleteLater()` |
| `src/shared/python/training/runtime/subprocess_driver.py:373` | `time.sleep(0.05)` |
| `src/shared/python/ui/qt/process_worker.py:85` | `self.process: subprocess.Popen / None = None` |
| `src/shared/python/ui/qt/widgets/document_reader.py:185` | `lbl.deleteLater()` |
| `src/shared/python/ui/qt/widgets/document_reader.py:200` | `item.widget().deleteLater()` |
| `src/shared/python/ui/recent_models.py:330` | `widget.deleteLater()` |
| `src/shared/python/ui/toast.py:307` | `self.deleteLater()` |
| `src/shared/python/workspace/capture_inspection_handoff.py:212` | `process: subprocess.Popen[str] / None = None` |
| `src/shared/python/workspace/capture_inspection_handoff.py:286` | `proc = subprocess.Popen(` |
| `src/shared/python/workspace/necromatcher_projection_process.py:38` | `self._process: subprocess.Popen[str] / None = None` |
| `src/shared/python/workspace/necromatcher_projection_process.py:44` | `def _start(self) -> subprocess.Popen[str]:` |
| `src/sim_run/worker.py:67` | `def reap_subprocess(proc: subprocess.Popen[Any], kill_timeout: float = 1.0) -> int:` |
| `src/sim_run/worker.py:205` | `proc: subprocess.Popen[Any],` |
| `src/sim_run/worker.py:298` | `proc = subprocess.Popen(` |
| `src/tools/capture_rig/goal_wizard.py:255` | `page.deleteLater()` |
| `src/tools/capture_rig/library_dialog.py:247` | `worker.deleteLater()` |
| `src/tools/capture_rig/match_panel.py:143` | `check.deleteLater()` |
| `src/tools/capture_rig/overlay_box.py:91` | `check.deleteLater()` |
| `src/tools/capture_rig/preview.py:249` | `time.sleep(0.005)` |
| `src/tools/capture_rig/reference_comparison.py:508` | `old.deleteLater()` |
| `src/tools/capture_rig/reference_library_dialog.py:157` | `worker.deleteLater()` |
| `src/tools/capture_rig/step_rail.py:244` | `widget.deleteLater()` |
| `src/tools/capture_rig/swing_export_actions.py:159` | `self._worker.deleteLater()` |
| `src/tools/capture_rig/swing_export_actions.py:163` | `self._progress.deleteLater()` |
| `src/tools/config_setup_wizard/gui.py:58` | `self.deleteLater()` |
| `src/tools/golf_simulator/_embed_adapter.py:52` | `widget.deleteLater()` |
| `src/tools/launch_monitor_analytics/_embed_adapter.py:40` | `widget.deleteLater()` |
| `src/tools/model_explorer/joint_manipulator.py:703` | `widget.deleteLater()` |
| `src/tools/model_explorer/results_loader_worker.py:103` | `self.deleteLater()` |
| `src/tools/model_explorer/results_playback_host.py:357` | `panel.deleteLater()` |
| `src/tools/model_explorer/run_dock.py:155` | `self.deleteLater()` |
| `src/tools/motion_matching/process_lifecycle.py:328` | `proc.deleteLater()` |
| `src/tools/native_viewer_export/backends/opensim_worker.py:105` | `time.sleep(0.5)` |
| `src/tools/native_viewer_export/backends/opensim_worker.py:433` | `time.sleep(3.0)` |
| `src/tools/native_viewer_export/backends/opensim_worker.py:437` | `time.sleep(SETTLE_S)` |
| `src/tools/native_viewer_export/backends/opensim_worker.py:472` | `time.sleep(SETTLE_S)` |
| `src/tools/putting_analytics_gui/_embed_adapter.py:39` | `widget.deleteLater()` |
| `src/tools/putting_analytics_gui/gui.py:243` | `self.deleteLater()` |
| `src/tools/putting_analytics_gui/gui.py:251` | `self.deleteLater()` |
| `src/tools/shadow_tracker/_embed_adapter.py:56` | `widget.deleteLater()` |
| `src/tools/shot_pattern_analysis/_embed_adapter.py:40` | `widget.deleteLater()` |
| `src/tools/shot_pattern_analysis/gui.py:521` | `time.sleep(0.2)` |
| `src/tools/shot_pattern_analysis/gui.py:620` | `self.deleteLater()` |
| `src/tools/shot_pattern_analysis/gui.py:624` | `self.deleteLater()` |
| `src/tools/spine_viewer/gui.py:299` | `time.sleep(0.01)` |
| `src/tools/spine_viewer/gui.py:368` | `canvas.deleteLater()` |
| `src/tools/swing_flight_pipeline/gui.py:551` | `old_widget.deleteLater()` |
