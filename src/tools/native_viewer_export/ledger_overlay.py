"""Energy ledger HUD readout for the native viewer export (#15692).

Adapts an audited :class:`LedgerViewerLinkageBundle` (Momentum & Energy Ledger Slice 4) to the
``Callable[[int], tuple[str, ...]]`` shape the overlay feed shows as HUD text. Engine-SDK-free.
"""

from __future__ import annotations

from collections.abc import Callable

from src.shared.python.physics.energy_ledger_contract import UNAVAILABLE, LedgerScalar
from src.shared.python.physics.energy_ledger_viewer_linkage import (
    LedgerViewerLinkageBundle,
    LinkedViewerFrame,
)

_NOT_AVAILABLE = "n/a"


def _channel(label: str, value: LedgerScalar, unit: str) -> str:
    """``label value unit``, or ``label n/a`` when the ledger could not compute it."""
    if value is UNAVAILABLE:
        return f"{label} {_NOT_AVAILABLE}"
    return f"{label} {float(value):.1f} {unit}"  # type: ignore[arg-type]


def _frame_lines(frame: LinkedViewerFrame, gated_reason: str) -> tuple[str, ...]:
    """HUD lines of one linked frame: the energy readout, then any ZTCF/ZVCF gate note."""
    head = "Energy ledger: " + ", ".join(
        (
            _channel("KE", frame.kinetic_energy_j, "J"),
            _channel("PE", frame.potential_energy_j, "J"),
            _channel("P", frame.mechanical_work_rate_w, "W"),
        )
    )
    if frame.decomposition_status != "gated_unavailable":
        return (head,)
    reason = f" ({gated_reason})" if gated_reason else ""
    return (head, f"ZTCF+ZVCF decomposition gated{reason}")


def ledger_hud_lines_fn(
    bundle: LedgerViewerLinkageBundle,
) -> Callable[[int], tuple[str, ...]]:
    """HUD lines by viewer frame index, read from ``bundle``'s linked ledger steps.

    Channels the ledger could not compute read ``n/a`` (never zero) and a gated ZTCF+ZVCF
    decomposition is named with its reason. Raises ``TypeError`` for a non-bundle and, from the
    returned function, ``IndexError`` for a viewer frame the bundle does not link.
    """
    if not isinstance(bundle, LedgerViewerLinkageBundle):
        raise TypeError(
            f"expected a LedgerViewerLinkageBundle, got {type(bundle).__name__}"
        )
    by_frame = {f.frame_index: f for f in bundle.linked_frames}
    reason = bundle.audit.ztcf_zvcf_reason

    def lines_at(index: int) -> tuple[str, ...]:
        """HUD lines of viewer frame ``index``."""
        frame = by_frame.get(int(index))
        if frame is None:
            raise IndexError(
                f"viewer frame {index} is not linked to the energy ledger "
                f"(linked frames {min(by_frame)}..{max(by_frame)})"
            )
        return _frame_lines(frame, reason)

    return lines_at
