"""Compile ViewerFrameState choices for the standalone offline RW3 page."""

import json
import sys
from src.shared.python.motion_pipeline import coordinate_frame as cf


def frame_table() -> dict[str, object]:
    """Enumerate signed address directions and dropdown choices with SO(3) checks."""
    table: dict[str, object] = {}
    for up in cf.SIGNED_AXES:
        spec = cf.CoordinateFrameSpec(
            up, cf.default_target_axis_for_up(up), source="anatomy_inferred"
        )
        table[up] = cf.ViewerFrameState(spec).validation_warnings()
        for declared in ("", *cf.SIGNED_AXES):
            state = cf.init_viewer_frame_state(None, None, y_screen=declared or None)
            for target in cf.SIGNED_AXES:
                if target[1] == up[1]:
                    continue
                choice = state.apply_user_override(up, target, confirmed=True)
                table[declared + ":" + up + target] = {
                    "matrix": cf.verify_proper_rotation(
                        choice.world_to_threejs_matrix(), atol=1e-12
                    ).tolist(),
                    "warnings": choice.validation_warnings(),
                    "badge": choice.confirmation_badge,
                }
    return table


if __name__ == "__main__":
    json.dump(frame_table(), sys.stdout)
