"""Shared motion dataset schemas, guards and tooling.

Part of the Motion Datasets series serving the MultiSenseGolf (#16344) and
NYCU GolfPose (#16430) integrations:

* :mod:`canonical` -- SI-unit, Z-up ``CanonicalSwingTrajectory`` schema.
* :mod:`inspect_html` -- deterministic static HTML inspector for a canonical
  trajectory.
* :mod:`cli` -- the ``ud-swing`` command line entry point.
* :mod:`retarget` -- two-stage MuJoCo retargeter (ADR-0059 coupled trunk).
* :mod:`golfpose_contract` -- NYCU GolfPose (17+5) ``golfpose_v1`` contract.
* :mod:`golfpose_adapter` -- ``golfpose_v1`` to canonical trajectory adapter.
* :mod:`golfpose_fit` -- confidence-gated GolfPose-to-MuJoCo IK bridge.
* :mod:`golfpose_analysis` -- fitted-swing wiring for downstream analysis.
* :mod:`eula_guard` -- EULA leak scanners for GolfPose-named payloads.
* :mod:`multisense_contract` -- fail-closed MultiSenseGolf PNS contracts.
* :mod:`multisense_adapter` -- PNS to canonical adapter and C3D/force-plate sync.
"""
