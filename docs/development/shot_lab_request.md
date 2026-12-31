# Shot Lab Replay Request

Desktop and Web can use the same [ShotRequest](../../src/shared/python/physics/shot_request.py)
for one batch of simulated deliveries. The golfer does not adapt. Variability
is assumed and distance is unvalidated (#15443).

## Version 1.0

Pass the resolved [scenario](shot_lab_geometry.md) and [spreads](shot_lab_sampling.md)
with the seed, attempt count and both source switches. Resolving presets once
keeps handedness and transfer fractions identical across clients. For custom
settings, start with `Scenario()` and its zero transfer fractions. The Web
client sends world-relative aim and hand-relative grip and alignment.
The shared delivery model applies the mirror sign once.

```python
from src.shared.python.physics.shot_presets import preset
from src.shared.python.physics.shot_request import ShotRequest
from src.shared.python.physics.shot_sampling import Spreads

request = ShotRequest(
    schema_version="1.0",
    scenario=preset("draw", left=True),
    spreads=Spreads(),
    seed=23,
    count=1000,
    setup=True,
    residual=True,
)
wire = request.model_dump_json()
replayed = ShotRequest.from_json(wire)
assert replayed.deliveries() == request.deliveries()
```

Read incoming JSON with `ShotRequest.from_json` to reject duplicate keys
before validation. Use `ShotRequest.model_json_schema()` for the field
names and types. The shared scenario and spread constructors enforce the
physical bounds. Both switches are booleans. Seeds must be integers between
−(2⁵³ − 1) and 2⁵³ − 1 inclusive so JavaScript can represent them exactly.
The request accepts 1 to 10,000 attempts, using the proposed export size
from the [integration spike](shot_lab_spike.md) as an allocation limit.

## Parity Check

Run `python3 -m pytest tests/unit/physics/test_shot_request.py`. Every preset
must reproduce the direct sampler's ordered attempts for either hand and
all four combinations of enabled sources. Ground contacts and misses keep
their positions. With Node installed, a separate case passes a custom
request through JavaScript JSON parsing and serialization before comparing
the deliveries. These checks establish interchange on the same Python
runtime. Client controls, plotting and end-to-end GUI verification remain
open under #18169.
