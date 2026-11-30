"""QC gates over decoded video output (epic #16066).

Importing the package stays dependency-free; the gate modules import numpy (and,
for the governed palette, the force-overlay package) themselves, so a caller can
reach one gate without pulling in the others.
"""

from __future__ import annotations

__all__: list[str] = []
