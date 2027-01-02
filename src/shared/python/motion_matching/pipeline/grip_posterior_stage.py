"""Opt-in use of the shared grip posterior by the ground-support pipeline (#18292).

The posterior (:mod:`~src.shared.python.motion_matching.grip_posterior`) maps
the lead hand frame to the club grip frame. For a full-body spec the hand frame
is the lead wrist's follower frame, and the grip frame has the club body's axes
with its origin at the wrist point, so ``child_to_follower`` (club from hand)
has rotation ``hand_to_club[:3, :3].T``. Fit observations must use that frame:
the club body origin is about a metre away and would tie rotation to the tight
translation prior.

Only the lead wrist rotation changes, and it is inferred. Without
``--grip-posterior`` the pipeline reads the committed spec unchanged.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.core.handedness import subject_handedness
from src.shared.python.motion_matching.execution.grip_rotation import (
    apply_grip_rotation,
)
from src.shared.python.motion_matching.full_body_spec import (
    canonical_sha256,
    validate_full_body_structure,
)
from src.shared.python.motion_matching.grip_fit import grip_rotation
from src.shared.python.motion_matching.grip_posterior import (
    DEFAULT_REFERENCE_TRANS_TOL_M,
    MATCHING_ROUTES,
    VERIFICATION_STATUSES,
    GripPosteriorPrior,
    RouteGripView,
)

#: Child body of the lead wrist joint (the lead hand is the club body).
LEAD_CHILD_SUFFIX = "Clubface Vector"


def _lead_wrist(document: Mapping[str, Any]) -> dict[str, Any]:
    for joint in document["joints"]:
        if joint["child"].endswith(LEAD_CHILD_SUFFIX):
            return joint  # type: ignore[no-any-return]
    raise ValueError(f"document has no lead wrist joint ({LEAD_CHILD_SUFFIX})")


def lead_grip_prior(document: Mapping[str, Any]) -> GripPosteriorPrior:
    """Prior centred on the spec's own lead grip, for ``fit_grip_posterior``."""
    c2f = np.asarray(_lead_wrist(document)["child_to_follower"], dtype=float)
    return GripPosteriorPrior(
        mean_rotvec_rad=Rotation.from_matrix(c2f[:3, :3].T).as_rotvec()
    )


def _require_accepted(view: RouteGripView) -> None:
    if view.route not in MATCHING_ROUTES:
        raise ValueError(f"route must be one of {MATCHING_ROUTES}")
    if view.verification_status not in VERIFICATION_STATUSES:
        raise ValueError(f"verification_status must be in {VERIFICATION_STATUSES}")
    if view.verification_status == "reference_failed":
        raise ValueError("grip posterior disagrees with its marked reference")
    if view.overall_passed is not True:
        raise ValueError("grip posterior did not pass its address checks")


def apply_grip_posterior(
    document: Mapping[str, Any], view: RouteGripView
) -> dict[str, Any]:
    """Copy of ``document`` whose lead wrist rotation is the posterior's.

    Raises ``ValueError`` for a posterior that failed its checks, one that
    moves the wrist more than 5 mm off the spec's wrist point, a left-handed
    document, or a configured grip (``subject.grip_config``), which this would
    contradict. Postconditions: the input is not mutated; translations, bodies
    and the trail closure are unchanged; ``grip_posterior`` records the parent
    hash and the verification status; the result is structurally valid and
    marked ``unqualified``, since its upper body is no longer the qualified one.
    """
    _require_accepted(view)
    if subject_handedness(document) != "right":
        raise ValueError("grip posterior supports right-handed documents only")
    subject = document.get("subject", {})
    if "grip_config" in subject:
        raise ValueError("document has a configured grip (subject.grip_config)")
    transform = np.asarray(view.hand_to_club, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("hand_to_club must be a finite 4x4 transform")
    rotation = Rotation.from_matrix(transform[:3, :3]).as_matrix().T
    if np.linalg.norm(transform[:3, 3]) > DEFAULT_REFERENCE_TRANS_TOL_M:
        raise ValueError("grip posterior moves the wrist off the spec's wrist point")
    c2f = np.asarray(_lead_wrist(document)["child_to_follower"], dtype=float)
    recorded = subject.get("grip_rotation_deg", {}).get("L")
    if recorded is None:
        out = copy.deepcopy(dict(document))
        c2f[:3, :3] = rotation
        _lead_wrist(out)["child_to_follower"] = c2f.tolist()
    else:
        total = grip_rotation(recorded) @ c2f[:3, :3].T @ rotation
        angles = Rotation.from_matrix(total).as_euler("xyz", degrees=True)
        out, _ = apply_grip_rotation(document, {"L": angles.tolist()})
    out["grip_posterior"] = {
        "evidence": "inferred",
        "verification_status": view.verification_status,
        "validation_source": view.validation_source,
        "parent_spec_canonical_sha256": canonical_sha256(document),
    }
    qualification = str(out.get("upper_body_qualification", ""))
    if "unqualified" not in qualification:
        out["upper_body_qualification"] = (
            f"unqualified: inferred grip posterior (#18292); was {qualification}"
        )
    validate_full_body_structure(out)
    return out


def save_grip_view(view: RouteGripView, path: Path) -> None:
    """Write the part of ``view`` the pipeline consumes. Keep the file local."""
    _require_accepted(view)
    record = {
        "route": view.route,
        "hand_to_club": np.asarray(view.hand_to_club).tolist(),
        "params": np.asarray(view.params).tolist(),
        "covariance": np.asarray(view.covariance).tolist(),
        "channel_labels": view.channel_labels,
        "validation_source": view.validation_source,
        "overall_passed": view.overall_passed,
        "verification_status": view.verification_status,
    }
    Path(path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def load_grip_view(path: Path) -> RouteGripView:
    """Read a :func:`save_grip_view` file, failing closed on a partial one."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        for name in ("hand_to_club", "params", "covariance"):
            record[name] = np.asarray(record[name], dtype=float)
        view = RouteGripView(**record)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not a grip posterior file: {path}") from exc
    _require_accepted(view)
    return view


def add_grip_posterior_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--grip-posterior`` (off by default) to the pipeline parser."""
    parser.add_argument(
        "--grip-posterior",
        type=Path,
        help="saved grip posterior replacing the spec's lead wrist rotation "
        "(inferred, #18292)",
    )


def apply_from_args(
    document: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """``document`` itself without the flag, else the posterior applied to it."""
    path = getattr(args, "grip_posterior", None)
    if path is None:
        return document
    if args.anthropometric or args.recalibrate_upper:
        raise ValueError(
            "--grip-posterior cannot be combined with options that rebuild the "
            "arm joints (--anthropometric, --recalibrate-upper)"
        )
    return apply_grip_posterior(document, load_grip_view(path))
