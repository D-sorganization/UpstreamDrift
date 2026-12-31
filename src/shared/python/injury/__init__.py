"""
Injury Prevention and Risk Assessment Module

This module provides biomechanical analysis tools for assessing injury risk
during the golf swing, with a focus on the lumbar spine (the most common
site of golf-related injuries).

Key Components:
- SpinalLoadAnalyzer: Calculate compression, shear, and torsion forces on the lumbar spine
- JointStressAnalyzer: Assess stress on all major joints (hip, shoulder, wrist, knee, elbow)
- InjuryRiskScorer: Aggregate screening scores (heuristic bands, not clinical limits)
- SwingModificationRecommender: Suggest safer swing alternatives

Scientific Foundation:
- Low back pain affects 25-58% of golfers (highest injury incidence)
- Compressive forces can reach 8x body weight on L4-L5 during the swing
- The "crunch factor" from lateral bending creates asymmetric vertebral loading
- Modern swing X-factor stretch increases thoracolumbar loading

References:
- Lindsay & Horton (2002) The lumbar spine and low back pain in golf
- Cole & Grimshaw (2008) Biomechanics of the Modern Golf Swing

Symbol imports are lazy (PEP 562) so that importing a light submodule such
as ``injury_risk`` (used by the headless ``injury_analysis`` tool contract)
does not drag in the spinal-load provider chain.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "SpinalLoadAnalyzer",
    "SpinalLoadResult",
    "SpinalRiskLevel",
    "SpinalLoadProvider",
    "HeuristicSpinalLoadProvider",
    "ModelSpinalLoadProvider",
    "HEURISTIC_PROVIDER_ID",
    "model_spinal_load_provider_from_receipt",
    "JointStressAnalyzer",
    "JointStressResult",
    "InjuryRiskScorer",
    "InjuryRiskReport",
    "RiskLevel",
    "SwingModificationRecommender",
    "SwingModification",
]

_EXPORTS: dict[str, str] = {
    "InjuryRiskReport": "injury_risk",
    "InjuryRiskScorer": "injury_risk",
    "RiskLevel": "injury_risk",
    "JointStressAnalyzer": "joint_stress",
    "JointStressResult": "joint_stress",
    "SpinalLoadAnalyzer": "spinal_load_analysis",
    "SpinalLoadResult": "spinal_load_analysis",
    "SpinalRiskLevel": "spinal_load_analysis",
    "HEURISTIC_PROVIDER_ID": "spinal_load_providers",
    "HeuristicSpinalLoadProvider": "spinal_load_providers",
    "ModelSpinalLoadProvider": "spinal_load_providers",
    "SpinalLoadProvider": "spinal_load_providers",
    "model_spinal_load_provider_from_receipt": "spinal_load_providers",
    "SwingModification": "swing_modifications",
    "SwingModificationRecommender": "swing_modifications",
}


def __getattr__(name: str) -> Any:
    submodule = _EXPORTS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{submodule}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
