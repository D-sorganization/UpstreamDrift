"""Size limits for the curves of one swing report (#17870).

The report reader enforces these limits and the API models publish them. They
live outside the ``swing_report`` package because importing that package needs
``jsonschema``, which the API must be able to start without.
"""

from __future__ import annotations

MAX_CURVE_FRAMES = 65_536
MAX_CURVE_CHANNELS = 128
