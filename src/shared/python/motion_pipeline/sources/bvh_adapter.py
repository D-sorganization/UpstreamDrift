"""BVH (BioVision Hierarchy) adapter for the motion capture pipeline.

Part of issues #4561 / #4563. Issue #5213 introduces an optional native
parser via the ``upstream_mocap_io`` Rust wheel; when that wheel is
installed the hot text-parsing loop is replaced with a Rust pass that
returns a (n_frames, num_dofs) numpy array. The pure-Python parser
remains the canonical fallback.

Handles BVH files from Move.ai, Rokoko, Blender, and similar
joint-hierarchy + Euler-rotation sources.

A BVH file has two sections:

- ``HIERARCHY`` - joint tree; each joint declares its ``OFFSET`` and ``CHANNELS``
- ``MOTION``    - per-frame channel values in declared order (rotations in degrees)

The header is authoritative (#17477). Rotation channels become ``q`` (radians)
in file order, matching each joint's ``axes``. Position channels never enter
``q``: they are kept, unscaled, in the trajectory metadata.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    JointDef,
    JointStateFrame,
    JointTrajectory,
    SkeletonRig,
)
from src.shared.python.motion_pipeline.sources.base import (
    MocapSourceAdapter,
    SourceMetadata,
)
from src.shared.python.motion_pipeline.sources.registry import register_adapter

try:  # pragma: no cover - native wheel may not be installed
    import upstream_mocap_io as _rust_io  # type: ignore[import-not-found]

    _HAS_RUST = True
except ImportError:  # pragma: no cover
    _rust_io = None  # type: ignore[assignment]
    _HAS_RUST = False

#: One ``(joint name, axis, is_rotation)`` entry per motion column.
ChannelLayout = list[tuple[str, str, bool]]

_CHANNEL_PATTERN = re.compile(r"([XYZ])(position|rotation)", re.IGNORECASE)
_DEFAULT_FRAME_TIME = 1.0 / 30.0


@register_adapter
class BVHAdapter(MocapSourceAdapter):
    """Adapter for BVH joint-hierarchy mocap files."""

    format_name = "bvh"
    file_extensions = (".bvh",)

    def __init__(self, up_axis: str = "+Y", length_unit: str | None = None) -> None:
        """Configure what a BVH header cannot declare.

        ``length_unit`` only labels offsets and translations; values are never
        rescaled. ``None`` records the unit as ``"unknown"``.
        """
        self.up_axis = up_axis
        self.length_unit = length_unit or "unknown"

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Return whether *path* is a readable BVH file starting with HIERARCHY."""
        p = Path(path)
        if p.suffix.lower() not in cls.file_extensions:
            return False
        try:
            with open(p, encoding="utf-8") as f:
                first = f.readline().strip().upper()
            return first == "HIERARCHY"
        except (OSError, UnicodeDecodeError):
            return False

    def metadata(self, path: Path) -> SourceMetadata:
        """Return the FPS and frame count declared by the file's MOTION header."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        frame_time_match = re.search(
            r"FRAME\s+TIME:\s*([\d.eE+-]+)", text, re.IGNORECASE
        )
        frames_match = re.search(r"FRAMES:\s*(\d+)", text, re.IGNORECASE)
        frame_time = (
            float(frame_time_match.group(1)) if frame_time_match else 1.0 / 30.0
        )
        if frame_time <= 0:
            frame_time = 1.0 / 30.0
        frame_count = int(frames_match.group(1)) if frames_match else 0
        fps = 1.0 / frame_time
        return SourceMetadata(
            format_name=self.format_name,
            fps=fps,
            frame_count=frame_count,
            unit_system="degrees",
            keypoint_schema=None,
            marker_set_name=None,
            notes=f"up_axis={self.up_axis}, length_unit={self.length_unit}",
        )

    def load(
        self,
        path: Path,
        calibration: Calibration | None = None,
    ) -> JointTrajectory:
        """Load *path* as a joint trajectory, preferring the native parser."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"BVH file not found: {p}")
        if _HAS_RUST:
            try:
                return self._load_via_rust(p)
            except Exception:  # pragma: no cover - parser disagreement  # noqa: BLE001
                # Fall through to the pure-Python parser on any Rust error
                # to preserve the byte-identical canonical-output contract.
                pass
        hierarchy, motion_text = self._split_sections(p.read_text(encoding="utf-8"))
        skeleton, layout = self._parse_hierarchy(hierarchy)
        motion, frame_time = self._parse_motion(motion_text, len(layout))
        return self._build_trajectory(p, skeleton, layout, motion, frame_time)

    def _load_via_rust(self, p: Path) -> JointTrajectory:
        """Parse the motion block via ``upstream_mocap_io``.

        The hierarchy still goes through the Python helper, so both paths share
        one channel layout and one trajectory builder.
        """
        hierarchy, _ = self._split_sections(p.read_text(encoding="utf-8"))
        skeleton, layout = self._parse_hierarchy(hierarchy)
        r = _rust_io.parse_bvh(str(p))
        motion = np.asarray(r["motion"], dtype=np.float64)
        frame_time = 1.0 / (float(r["fps"]) or 30.0)
        return self._build_trajectory(p, skeleton, layout, motion, frame_time)

    def _build_trajectory(
        self,
        p: Path,
        skeleton: SkeletonRig,
        layout: ChannelLayout,
        motion: np.ndarray,
        frame_time: float,
    ) -> JointTrajectory:
        """Split raw motion columns into joint angles and translations.

        Raises ``ValueError`` when *motion* is empty, non-finite, or does not
        have exactly one column per declared channel.
        """
        if motion.shape[0] == 0:
            raise ValueError("BVH file has MOTION section with no frames")
        if motion.shape[1] != len(layout):
            raise ValueError(
                f"BVH motion has {motion.shape[1]} values per row, "
                f"expected {len(layout)}"
            )
        if not np.isfinite(motion).all():
            raise ValueError("BVH motion contains non-finite values")

        rotation_columns = [i for i, (_, _, rotates) in enumerate(layout) if rotates]
        q = np.deg2rad(motion[:, rotation_columns]).tolist()
        # ``model_construct`` skips per-value validation; checked in bulk above.
        frames = [
            JointStateFrame.model_construct(
                timestamp=idx * frame_time,
                q=row,
                qdot=None,
                qddot=None,
                frame_index=idx,
            )
            for idx, row in enumerate(q)
        ]
        translations = self._translations(layout, motion)
        metadata: dict[str, Any] = {
            "source_file": str(p),
            "rotation_order_by_joint": skeleton.metadata["rotation_order_by_joint"],
            "up_axis": self.up_axis,
            "translation_units": self.length_unit,
        }
        root_translation = translations.pop(skeleton.root_joint, None)
        if root_translation is not None:
            metadata["root_translation"] = root_translation
        if translations:
            metadata["joint_translations"] = translations
        return JointTrajectory(
            id=f"bvh-{p.stem}", skeleton=skeleton, frames=frames, metadata=metadata
        )

    # ------------------------------------------------------------------
    # Parsing helpers

    @staticmethod
    def _translations(
        layout: ChannelLayout, motion: np.ndarray
    ) -> dict[str, list[list[float]]]:
        """Return per-frame ``[x, y, z]`` for each joint with position channels.

        An axis the joint does not declare is reported as zero.
        """
        by_joint: dict[str, np.ndarray] = {}
        for column, (joint, axis, rotates) in enumerate(layout):
            if rotates:
                continue
            xyz = by_joint.setdefault(joint, np.zeros((motion.shape[0], 3)))
            xyz[:, "XYZ".index(axis)] = motion[:, column]
        return {joint: xyz.tolist() for joint, xyz in by_joint.items()}

    @staticmethod
    def _split_sections(content: str) -> tuple[str, str]:
        m = re.search(r"\nMOTION\s*\n", content, re.IGNORECASE)
        if not m:
            raise ValueError("BVH file missing MOTION section")
        return content[: m.start()].strip(), content[m.end() :].strip()

    def _parse_hierarchy(self, hierarchy: str) -> tuple[SkeletonRig, ChannelLayout]:
        """Build the rig and the motion-column layout declared by the header.

        Raises ``ValueError`` on malformed ``OFFSET``/``CHANNELS`` declarations,
        duplicate joints, or joints without a rotation channel.
        """
        joints: dict[str, JointDef] = {}
        layout: ChannelLayout = []
        root_joint: str | None = None
        # Open braces; ``None`` marks an End Site, which is not a joint.
        stack: list[str | None] = []
        opening: str | None = None

        lines = (line.split() for line in hierarchy.splitlines())
        for tokens in lines:
            if not tokens:
                continue
            keyword, args = tokens[0].upper(), tokens[1:]
            if keyword in ("ROOT", "JOINT") and args:
                opening = args[0]
                if opening in joints:
                    raise ValueError(f"Duplicate BVH joint name {opening!r}")
                parent = stack[-1] if stack else None
                if keyword == "ROOT":
                    root_joint = opening
                joints[opening] = JointDef(name=opening, parent=parent)
                if parent is not None:
                    joints[parent].children.append(opening)
            elif keyword == "END":
                opening = None
            elif keyword == "}" and stack:
                stack.pop()
            elif stack and stack[-1] is not None:
                joint = joints[stack[-1]]
                if keyword == "OFFSET":
                    joint.tpose_offset = self._parse_offset(joint.name, args)
                elif keyword == "CHANNELS":
                    channels = list(self._parse_channels(joint.name, args))
                    joint.axes = [axis for _, axis, rot in channels if rot]  # type: ignore[misc]
                    layout.extend(channels)
            # K&R-style headers open the block on the declaring line.
            if tokens[-1] == "{":
                stack.append(opening)

        if not root_joint:
            raise ValueError("BVH file missing ROOT joint")
        unposed = joints.keys() - {name for name, _, rotates in layout if rotates}
        if unposed:
            raise ValueError(f"BVH joints without rotation CHANNELS: {sorted(unposed)}")
        skeleton = SkeletonRig(
            id="bvh-skeleton",
            joints=joints,
            root_joint=root_joint,
            up_axis=self.up_axis,  # type: ignore[arg-type]
            metadata={
                "rotation_order_by_joint": {
                    name: "".join(joint.axes) for name, joint in joints.items()
                },
                "length_unit": self.length_unit,
            },
        )
        return skeleton, layout

    @staticmethod
    def _parse_offset(joint: str, args: list[str]) -> list[float]:
        """Return the three finite OFFSET components declared for *joint*."""
        try:
            offset = [float(v) for v in args]
        except ValueError as e:
            raise ValueError(f"BVH joint {joint!r} has non-numeric OFFSET") from e
        if len(offset) != 3 or not np.isfinite(offset).all():
            raise ValueError(f"BVH joint {joint!r} OFFSET needs 3 finite values")
        return offset

    @staticmethod
    def _parse_channels(joint: str, args: list[str]) -> Iterator[tuple[str, str, bool]]:
        """Yield layout entries for one CHANNELS declaration, in file order."""
        names = args[1:]
        if not args or args[0] != str(len(names)):
            raise ValueError(f"BVH joint {joint!r} CHANNELS count does not match names")
        if len({name.upper() for name in names}) != len(names):
            raise ValueError(f"BVH joint {joint!r} CHANNELS repeat a channel")
        for name in names:
            match = _CHANNEL_PATTERN.fullmatch(name)
            if match is None:
                raise ValueError(f"BVH joint {joint!r} has unknown channel {name!r}")
            yield joint, match.group(1).upper(), match.group(2).lower() == "rotation"

    @staticmethod
    def _parse_motion(motion: str, width: int) -> tuple[np.ndarray, float]:
        """Return the raw ``(frames, width)`` motion matrix and frame time.

        Raises ``ValueError`` for non-numeric rows or rows without *width* values.
        """
        frame_time = _DEFAULT_FRAME_TIME
        rows: list[list[float]] = []
        for line in motion.splitlines():
            stripped = line.strip()
            header = stripped.upper()
            if not stripped or header.startswith("FRAMES:"):
                continue
            if header.startswith("FRAME TIME:"):
                try:
                    frame_time = float(stripped.split(":", 1)[1])
                except ValueError:
                    frame_time = _DEFAULT_FRAME_TIME
                continue
            try:
                row = [float(v) for v in stripped.split()]
            except ValueError as e:
                raise ValueError(
                    f"BVH motion row {len(rows)} has non-numeric data: {stripped!r}"
                ) from e
            if len(row) != width:
                raise ValueError(
                    f"BVH motion row {len(rows)} has {len(row)} values, "
                    f"expected {width}"
                )
            rows.append(row)
        if not frame_time > 0:
            frame_time = _DEFAULT_FRAME_TIME
        return np.array(rows, dtype=np.float64).reshape(-1, width), frame_time
