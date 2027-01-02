"""Apply the population segment inertia to a golfer spec (#18594).

:func:`golfer_document` builds the ``map_golfer`` input from the spec's own
subject and joints; :func:`with_mapped_inertia` applies it. The de Leva table
priors are used, whose masses close on the subject's body mass.

The head axis is taken as vertical (tilt 0), the model's neutral pose. No
head tilt has been measured. Both inputs are provisional population values.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.shared.python.body_segment_parameters.segment_mapping import map_golfer
from src.shared.python.body_segment_parameters.segment_solids import build_segments

Record = dict[str, Any]
_NEUTRAL_HEAD_TILT_DEG = 0.0


def _joint_offset(spec: Mapping[str, Any], body: str) -> Any:
    """Parent-frame position of the one joint whose child is named ``body``."""
    found = [j for j in spec["joints"] if j["child"].rsplit("/", 1)[-1] == body]
    if len(found) != 1:
        raise ValueError(f"golfer spec needs exactly one joint to {body}")
    return np.asarray(found[0]["parent_to_base"], dtype=float)[:3, 3]


def _foot_landmarks(spec: Mapping[str, Any], side: str) -> tuple[float, float, float]:
    """Ankle-to-subtalar spacing, heel-to-ankle and heel-to-MTP distances in m.

    The calcaneus origin is the heel and x points forward.
    """
    subtalar = _joint_offset(spec, f"calcn_{side}")
    mtp = _joint_offset(spec, f"toes_{side}")[0]
    return float(np.linalg.norm(subtalar)), float(-subtalar[0]), float(mtp)


def golfer_document(spec: Mapping[str, Any]) -> Record:
    """The ``map_golfer`` document for ``spec``'s subject and foot geometry.

    Raises:
        ValueError: ``spec`` lacks the subject's stature or mass, or a foot
            joint.
    """
    try:
        subject = spec["subject"]
        stature, mass = subject["stature_m"], subject["mass_kg"]
        feet = {side: _foot_landmarks(spec, side) for side in "lr"}
    except (KeyError, TypeError) as exc:
        raise ValueError(f"incomplete golfer spec: {exc!r}") from exc
    segments = build_segments(stature, mass, feet)
    segments["head"]["head_body_frame"] = {
        "cerv_to_vert_tilt_forward_deg": _NEUTRAL_HEAD_TILT_DEG
    }
    return {"segments": segments, "foot_landmarks_m": feet, "body_mass_kg": mass}


def with_mapped_inertia(spec: Mapping[str, Any]) -> Record:
    """``spec`` with every body segment's inertia taken from ``map_golfer``.

    Postconditions: the input is not mutated; the non-club solid masses sum to
    ``subject.mass_kg``.

    Raises:
        ValueError: see :func:`golfer_document` and ``map_golfer``.
    """
    return map_golfer(dict(spec), golfer_document(spec), "prior")
