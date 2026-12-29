"""Size limits for the curves of one swing report (#17870).

The report reader enforces these limits and the API models publish them. They
live outside the ``swing_report`` package because importing that package needs
``jsonschema``, which the API must be able to start without.
"""

from __future__ import annotations

MAX_CURVE_FRAMES = 65_536
MAX_CURVE_CHANNELS = 128
MAX_JSON_DEPTH = 32


def json_depth_exceeded(body: bytes, max_depth: int = MAX_JSON_DEPTH) -> bool:
    """Return True when JSON containers nest past ``max_depth`` (strings skipped)."""
    depth = 0
    in_string = False
    escaped = False
    for byte in body:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # quote
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x7B, 0x5B):  # { [
            depth += 1
            if depth > max_depth:
                return True
        elif byte in (0x7D, 0x5D):  # } ]
            depth = max(depth - 1, 0)
    return False
