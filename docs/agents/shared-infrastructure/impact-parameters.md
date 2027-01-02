### Impact Parameters

`src/shared/python/impact_parameters/` — the target-line club delivery at impact for every engine (GCV-15, #11721).

- `TargetFrame` (`target_frame.py`) — the target line, up and handedness; the UpstreamDrift default is Z-up with the target along -Y (ADR-0041).
- `ClubheadSeries` and `adapters/` — clubhead pose and twist series from MuJoCo, MyoSuite, Drake, Pinocchio, OpenSim and Simscape; `select_impact_index` picks the impact sample. Simscape has no clubhead orientation, so face quantities are unavailable.
- `extract_impact_parameters` returns `ImpactParameters` at the last pre-contact state (speed, attack angle, path, face, face-to-path, dynamic and spin loft, swing direction and plane, low point, toe/high, smash factor). The optional `BallObservation` carries the impact-model ball contact point, speed and calibration status that the smash factor needs. An unavailable quantity is `None` with its reason in `unavailable`, never zero.
- `tools_gateway` maps the result onto the Tools D-plane (`load_tools_delivery_gateway`); keep the Tools runtime behind this gateway.
- `shaft_delivery_effect` compares one chain-shaft MuJoCo rollout with its shaft straightened at the same instant: speed, face, loft and flight deltas (#15443).
- `panel_model.build_impact_card` feeds the impact card in the PyQt and web panels.
