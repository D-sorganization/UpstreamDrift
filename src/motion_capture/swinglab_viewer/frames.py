"""Compile ViewerFrameState choices for the standalone offline RW3 page."""

import json
import sys
import numpy as np
from src.shared.python.motion_pipeline.coordinate_frame import (
    SIGNED_AXES,
    init_viewer_frame_state,
    axis_to_vector,
    verify_proper_rotation,
)


def frame_table() -> dict[str, object]:
    """Enumerate signed address directions and dropdown choices with SO(3) checks."""
    table: dict[str, object] = {}
    for declared in ("", *SIGNED_AXES):
        for up in ("", *SIGNED_AXES):
            markers = np.array([axis_to_vector(up), np.zeros(3)]) if up else None
            state = init_viewer_frame_state(
                markers, ["Head", "LANK"] if up else None, y_screen=declared or None
            )
            table[declared + ":" + up] = state.spec.up_axis
            if not up:
                continue
            for target in SIGNED_AXES:
                if target[1] == up[1]:
                    continue
                choice = state.apply_user_override(up, target, confirmed=True)
                table[declared + ":" + up + target] = {
                    "matrix": verify_proper_rotation(
                        choice.world_to_threejs_matrix(), atol=1e-12
                    ).tolist(),
                    "warnings": state.validation_warnings(),
                    "badge": choice.confirmation_badge,
                }
    return table


if __name__ == "__main__":
    json.dump(frame_table(), sys.stdout)
