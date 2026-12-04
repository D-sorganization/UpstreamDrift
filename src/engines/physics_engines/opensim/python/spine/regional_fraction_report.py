"""Redacted regional-fraction report for an OpenSim model's couplers (SPN-8c, #12755).

Composes :func:`extract_coupling_law` (SPN-8b) with the pure, engine-agnostic
:func:`compare_regional_fractions` so a model's own coupler assumptions can be
compared with a shipped reference law such as ``bruno2015_regional``.  All
fraction math lives in :mod:`src.shared.python.spine.coupling_report`; this
module only wires the extraction to the comparison.
"""

from __future__ import annotations

from pathlib import Path

from src.engines.physics_engines.opensim.python.spine import coupler_extraction
from src.engines.physics_engines.opensim.python.spine.inventory import SpineInventory
from src.shared.python.spine.coupling_data import coupling_law
from src.shared.python.spine.coupling_report import (
    PhiSpec,
    RegionalFractionReport,
    compare_regional_fractions,
)

__all__ = ["report_extracted_regional_fractions"]


def report_extracted_regional_fractions(
    model: str | Path | object,
    inventory: SpineInventory,
    *,
    reference_law_id: str = "bruno2015_regional",
    law_id: str | None = None,
    version: str = "extracted",
    citation: str = "Extracted at runtime from OpenSim model couplers",
    extracted_phi: PhiSpec = None,
    probe_angle_rad: float = 0.1,
) -> RegionalFractionReport:
    """Extract couplers from ``model`` and compare regional fractions to a reference.

    Returns a redacted :class:`RegionalFractionReport` containing only law
    identifiers, ISB axis names and dimensionless regional fractions—never
    file paths, inertias, muscle parameters or stiffness values.

    Preconditions: same as :func:`extract_coupling_law` and
    :func:`compare_regional_fractions`; ``reference_law_id`` names an
    available shipped coupling law in ``src/config/spine_coupling_laws.json``.
    """
    if not isinstance(inventory, SpineInventory):
        raise TypeError(
            f"inventory must be a SpineInventory, got {type(inventory).__name__}"
        )
    effective_id = law_id if law_id is not None else f"{inventory.model_id}_extracted"
    extracted = coupler_extraction.extract_coupling_law(
        model,
        inventory,
        law_id=effective_id,
        version=version,
        citation=citation,
    )
    reference = coupling_law(reference_law_id)
    return compare_regional_fractions(
        extracted,
        reference,
        extracted_phi=extracted_phi,
        probe_angle_rad=probe_angle_rad,
    )
