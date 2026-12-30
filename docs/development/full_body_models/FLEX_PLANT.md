# Named Flexible Plant and Passive Shaft Convergence

## State and Commands

`NamedFlexPlant` binds to an existing `NativeMujocoFullBodyModel`. Use
`plant.names` for the complete specification order and `plant.controls` for
the subset that can receive effort. The compiled scalar joints determine the
native addresses. The 41-coordinate body and the current reference driver
with three additional neck coordinates each have eight passive bend joints.

```python
import json
from src.engines.physics_engines.mujoco.python.flex_plant import NamedFlexPlant
from src.engines.physics_engines.mujoco.python.full_body_model import NativeMujocoFullBodyModel
from src.shared.python.motion_matching.execution.golfer_reference_specs import reference_spec

adapter = NativeMujocoFullBodyModel(json.dumps(reference_spec("driver")).encode())
plant = NamedFlexPlant(adapter)
q, v = plant.state()
plant.set_state(q, v)
effort = dict.fromkeys(plant.names, 0.0)
effort["SpineInputX"] = 1.0
plant.command(effort)
```

Slides use metres, metres per second and newtons. Hinges use radians,
radians per second and newton metres. A command replaces all applied
generalized forces. Supply explicit zeros for all six pelvis coordinates and
every shaft coordinate. Contact and passive spring forces remain separate.
Writing state changes positions and velocities only. The caller controls
time, integration, external loads and any reset of solver history.

## Passive Release Calculation

The test uses the shared four-link Stiff driver chain, with its calibrated
springs, damping and head inertia. Clamp the grip in zero gravity. At rest,
let J be the world-z row of the head-centre site Jacobian and K the diagonal
joint stiffness matrix. Set the initial bend to
`0.020 K⁻¹ Jᵀ / (J K⁻¹ Jᵀ)` with zero rates, a linearized 20 mm deflection.
Release without forcing for 0.5 s using MuJoCo implicitfast and native
`mj_step`. Refresh kinematics after each step before sampling the site.

Compare each run's peak world linear speed to the 0.125 ms reference.
The absolute peak difference divided by the fine peak must be below 1%.
At all 2,001 common sample times, including both endpoints, compute the
Euclidean distance between head positions. The square root of the mean
squared distance must be below 2 mm. Reject simulator warnings, nonfinite
samples and zero peaks.

MuJoCo 3.8.0 produced 0.619007 m/s at 0.25 ms and 0.619029 m/s at
0.125 ms. The relative error was 0.00361% and position RMS was 0.021 mm.
This checks passive integration only. It provides no validation of ground
contact, grip coupling or a full swing under feedback or open-loop control.

```bash
python -m pytest -q tests/unit/engines/mujoco/test_flex_plant.py
```
