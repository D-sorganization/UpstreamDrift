"""Standalone, local grip and head rotation study for an optical C3D."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Sequence
import hashlib
from html import escape
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .club_rotation import ClubRotation, club_rotation
from .loaders._marker_clusters import CLUBHEAD_CLUSTER, GRIP_CLUSTER
from .loaders.c3d_body import read_c3d_marker_arrays


def _selection(study: ClubRotation, sample: int | None) -> int:
    """Honor an explicit paired sample or open at maximum paired head speed."""
    paired = np.isfinite(study.head[:, 0]) & np.isfinite(study.grip[:, 0])
    if sample is None:
        return int(np.argmax(np.where(paired, study.head[:, 0], -np.inf)))
    if (
        isinstance(sample, bool)
        or not isinstance(sample, int)
        or not 0 <= sample < len(paired)
        or not paired[sample]
    ):
        raise ValueError("Choose a sample with two supported rates")
    return sample


def rotation_html(
    time_s: ArrayLike,
    grip_m: ArrayLike,
    head_m: ArrayLike,
    *,
    title: str = "Club rotation",
    sample: int | None = None,
) -> str:
    """Render a self-contained report without paths, raw poses or external assets.

    The supplied sample is zero-based. Data attributes are escaped separately
    from the script, which is the only executable block allowed by the CSP.
    """
    if not isinstance(title, str) or not title.strip() or len(title) > 120:
        raise ValueError("Use a nonempty title of up to 120 characters")
    study = club_rotation(time_s, grip_m, head_m)
    values = np.column_stack((study.times, study.grip, study.head))
    trial = {
        "title": title.strip(),
        "reference": study.reference,
        "sample": _selection(study, sample),
        "stepLimit": study.step_limit,
        "rows": [[None if np.isnan(x) else float(x) for x in row] for row in values],
    }
    template = (
        files(__package__)
        .joinpath("club_rotation_view.html")
        .read_text(encoding="utf-8")
    )
    code = template.partition("<script>")[2].partition("</script>")[0]
    digest = hashlib.sha256(code.encode("utf-8")).digest()
    content = template.replace("@@digest@@", base64.b64encode(digest).decode("ascii"))
    return content.replace(
        "@@trial@@", escape(json.dumps(trial, allow_nan=False, separators=(",", ":")))
    )


def _from_file(path: Path, title: str, sample: int | None) -> str:
    """Use the canonical source-frame C3D reader and its metre conversion."""
    sites = (*GRIP_CLUSTER, *CLUBHEAD_CLUSTER)
    metadata, times, markers = read_c3d_marker_arrays(path, sites)
    if metadata.units.strip().lower() not in {"m", "mm"}:
        raise ValueError("Use a C3D declaring m or mm")
    if any(metadata.marker_labels.count(site) != 1 for site in sites):
        raise ValueError("Each club site must occur exactly once")
    grip = np.stack([markers[name] for name in GRIP_CLUSTER], axis=1)
    head = np.stack([markers[name] for name in CLUBHEAD_CLUSTER], axis=1)
    return rotation_html(times, grip, head, title=title, sample=sample)


def main(argv: Sequence[str] | None = None) -> None:
    """Write one new local HTML report and never overwrite an existing file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path, help="New .html path")
    parser.add_argument("--title", default="Club rotation")
    parser.add_argument("--sample", type=int, help="Initial zero-based paired sample")
    args = parser.parse_args(argv)
    output: Path = args.output
    if output.suffix.lower() != ".html":
        parser.error("Output must be an HTML file")
    try:
        document = _from_file(args.capture, args.title, args.sample)
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(document)
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
