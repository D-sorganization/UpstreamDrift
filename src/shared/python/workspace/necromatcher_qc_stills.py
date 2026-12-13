"""Deterministic five-keyframe visual QC selection for NecroMatcher fit stills.

Selection maps source frame indices to review labels; it never infers physics.
A supplied impact frame anchors the five swing phases, otherwise the frames are
evenly spaced and labelled as spacing rather than as phases.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Sequence

import numpy as np

from src.shared.python.workspace.necromatcher import NecromatcherLibrary
from src.shared.python.workspace.necromatcher_native import load_native_fit_binding
from src.shared.python.workspace.necromatcher_video import export_fit_stills

if TYPE_CHECKING:  # pragma: no cover - annotations stay light for the facade
    from src.shared.python.body_part_viz.overlay_options import ShapeOverlayOptions
    from src.shared.python.motion_matching.historical_fit import ShaftAxisEvidence
    from src.shared.python.workspace.necromatcher_caption import CaptionOverlayOptions
    from src.shared.python.workspace.necromatcher_fit_visual import FitVisualPackage

QC_FIVE_LABELS: Final = ("address", "top", "impact", "follow_through", "finish")
EVENLY_SPACED_LABELS: Final = ("frame_1", "frame_2", "frame_3", "frame_4", "frame_5")
IMPACT_ANCHORED_METHOD: Final = "impact_anchored"
EVENLY_SPACED_METHOD: Final = "evenly_spaced_no_impact"
_LABEL_BAR_HEIGHT: Final = 28


@dataclass(frozen=True)
class QCKeyframe:
    """One review label bound to one source frame index."""

    label: str
    frame_index: int


@dataclass(frozen=True)
class QCKeyframeSelection:
    """Labelled selection plus the method that honestly produced it."""

    method: str
    keyframes: tuple[QCKeyframe, ...]

    def to_record(self) -> dict[str, Any]:
        """Serialise the method and ordered labels for a companion receipt."""
        return {
            "method": self.method,
            "frames": [
                {"label": item.label, "frame_index": item.frame_index}
                for item in self.keyframes
            ],
        }


def _ordered_distinct(indices: Sequence[int]) -> tuple[int, ...]:
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("QC frame indices must be nonnegative integers")
    ordered = tuple(dict.fromkeys(indices))
    if len(ordered) < 5:
        raise ValueError("Five-keyframe QC requires at least five distinct frames")
    return ordered


def _nearest(candidates: range, ideal: float) -> int:
    return min(candidates, key=lambda position: (abs(position - ideal), position))


def select_qc_keyframes(
    frame_indices: Sequence[int], *, impact_frame: int | None = None
) -> QCKeyframeSelection:
    """Map at least five distinct fit frames onto five deterministic QC labels.

    Preconditions: ``frame_indices`` are nonnegative integers with at least five
    distinct values; ``impact_frame``, when supplied, belongs to them and leaves
    distinct frames for every phase. Postconditions: the five selected indices
    are distinct and ordered; without an impact frame no swing phase is claimed.
    """
    ordered = _ordered_distinct(frame_indices)
    if impact_frame is None:
        positions = [i * (len(ordered) - 1) // 4 for i in range(5)]
        return QCKeyframeSelection(
            EVENLY_SPACED_METHOD,
            tuple(
                QCKeyframe(label, ordered[position])
                for label, position in zip(EVENLY_SPACED_LABELS, positions, strict=True)
            ),
        )
    if type(impact_frame) is not int or impact_frame not in ordered:
        raise ValueError("Impact frame must belong to the fit frames")
    impact = ordered.index(impact_frame)
    if impact < 2 or impact > len(ordered) - 3:
        raise ValueError(
            "Impact frame must leave distinct frames for address, top, "
            "follow-through and finish"
        )
    top = _nearest(range(1, impact), impact / 2)
    follow = _nearest(
        range(impact + 1, len(ordered) - 1), (impact + len(ordered) - 1) / 2
    )
    anchored = (0, top, impact, follow, len(ordered) - 1)
    return QCKeyframeSelection(
        IMPACT_ANCHORED_METHOD,
        tuple(
            QCKeyframe(label, ordered[position])
            for label, position in zip(QC_FIVE_LABELS, anchored, strict=True)
        ),
    )


def _labelled_tile(label: str, image: np.ndarray, width: int) -> np.ndarray:
    import cv2

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Contact sheet stills must be 3-channel uint8 BGR images")
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    bar: np.ndarray = np.full((_LABEL_BAR_HEIGHT, width, 3), 24, dtype=np.uint8)
    cv2.putText(bar, label, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))
    return np.vstack([bar, tile])


def build_qc_contact_sheet(
    frames: Sequence[tuple[str, np.ndarray]], *, tile_width: int = 480
) -> np.ndarray:
    """Compose one labelled tile per keyframe into a single-row BGR sheet.

    Preconditions: unique nonempty labels and 3-channel uint8 stills of equal
    aspect. Postcondition: tiles share width and height and keep label order.
    """
    if not frames or type(tile_width) is not int or tile_width <= 0:
        raise ValueError("Contact sheet needs stills and a positive integer width")
    labels = [label for label, _ in frames]
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Contact sheet labels must be unique and nonempty")
    if len(set(labels)) != len(labels):
        raise ValueError("Contact sheet labels must be unique and nonempty")
    tiles = [_labelled_tile(label, image, tile_width) for label, image in frames]
    shape = tiles[0].shape
    if any(tile.shape != shape for tile in tiles):
        raise ValueError("Contact sheet stills must share dimensions")
    return np.hstack(tiles)


def _read_png(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"QC still could not be read: {path.name}")
    return image


def _write_png(path: Path, image: np.ndarray) -> None:
    import cv2

    if not cv2.imwrite(str(path), image):
        raise ValueError(f"QC contact sheet could not be encoded: {path.name}")
    restored = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if restored is None or not np.array_equal(restored, image):
        raise ValueError("QC contact sheet failed lossless readback verification")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_fit_qc_stills(
    library: NecromatcherLibrary,
    fit_id: str,
    destination: Path,
    *,
    impact_frame: int | None = None,
    shaft_evidence: ShaftAxisEvidence | None = None,
    shape_overlay: ShapeOverlayOptions | None = None,
    caption_overlay: CaptionOverlayOptions | None = None,
    visual_package: FitVisualPackage | None = None,
) -> dict[str, Any]:
    """Export five selected QC stills, a selection receipt and a contact sheet.

    Preconditions: the bound fit has at least five distinct frames and, when
    supplied, ``impact_frame`` leaves distinct phase neighbours. Postconditions:
    the existing stills path publishes its manifest with unchanged physics,
    camera binding and qualification claims; the companion receipt and contact
    sheet only add review labels beside the immutable stills.
    """
    binding = load_native_fit_binding(library, fit_id)
    selection = select_qc_keyframes(
        binding.fit["frame_indices"], impact_frame=impact_frame
    )
    destination = Path(destination)
    manifest = export_fit_stills(
        library,
        fit_id,
        destination,
        selected_frames=tuple(item.frame_index for item in selection.keyframes),
        shaft_evidence=shaft_evidence,
        shape_overlay=shape_overlay,
        caption_overlay=caption_overlay,
        visual_package=visual_package,
    )
    sheet = build_qc_contact_sheet(
        [
            (item.label, _read_png(destination / f"frame-{item.frame_index:06d}.png"))
            for item in selection.keyframes
        ]
    )
    sheet_path = destination / "qc-contact-sheet.png"
    _write_png(sheet_path, sheet)
    record = selection.to_record()
    record["stills_manifest_sha256"] = _sha256(destination / "manifest.json")
    record["contact_sheet"] = {"path": sheet_path.name, "sha256": _sha256(sheet_path)}
    (destination / "qc-selection.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return {"selection": record, "manifest": manifest}
