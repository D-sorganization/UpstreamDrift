"""Per-schema body models for skeletons inferred from markers (#17483).

A rig in which every marker is a leaf of one origin root cannot follow the
markers: a leaf's own rotation never moves the leaf. Here each marker hangs
from its anatomical parent, so rotating the shoulder carries the elbow and
wrist along.

Conventions and limits:

* Offsets are frame-0 differences in the capture frame and units, so the
  neutral pose (all joint angles zero) reproduces frame 0 exactly.
* Every joint is an unlimited X-Y-Z ball joint. Twist about a bone with no
  off-axis marker is unobservable, as is the rotation of an end marker.
* Joint centres are the markers themselves or marker midpoints. This is
  kinematic tracking support, not anatomical joint-centre estimation.
* Rig joints are revolute only, so the pelvis centre stays at its frame-0
  position; translation of the pelvis is not represented.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..contracts import JointDef, MarkerFrame, MarkerTrajectory, SkeletonRig
from ..sources.opencap_markers import OPENCAP_MARKER_SET_NAME
from .marker_maps import IOR, THEIA, VICON_FULL_BODY

PELVIS = "_pelvis"
_THORAX = "_thorax"
_NECK = "_neck"


@dataclass(frozen=True)
class BodyModel:
    """Topology of one marker schema.

    Attributes:
        centres: Virtual joint -> markers whose mean locates it in frame 0.
        parents: Joint (virtual or marker) -> parent joint. ``PELVIS`` is the
            root and has no entry.
    """

    centres: Mapping[str, tuple[str, ...]]
    parents: Mapping[str, str]


def _mirrored(left: Mapping[str, str], prefixes: tuple[str, str]) -> dict[str, str]:
    """Return ``left`` plus its right-side copy, swapping the side prefix."""
    source, target = prefixes

    def swap(name: str) -> str:
        return target + name[len(source) :] if name.startswith(source) else name

    return {**left, **{swap(child): swap(parent) for child, parent in left.items()}}


# COCO-17, BODY_25 and MediaPipe-33 share one vocabulary; a schema that does not
# report a marker simply leaves that branch out.
_KEYPOINT_MODEL = BodyModel(
    centres={
        PELVIS: ("left_hip", "right_hip"),
        _THORAX: ("left_hip", "right_hip"),
        _NECK: ("left_shoulder", "right_shoulder"),
    },
    parents={
        _THORAX: PELVIS,
        _NECK: _THORAX,
        "mid_hip": PELVIS,
        "neck": _THORAX,
        "nose": _NECK,
        "mouth_left": _NECK,
        "mouth_right": _NECK,
        **_mirrored(
            {
                "left_eye": _NECK,
                "left_eye_inner": _NECK,
                "left_eye_outer": _NECK,
                "left_ear": _NECK,
                "left_shoulder": _THORAX,
                "left_elbow": "left_shoulder",
                "left_wrist": "left_elbow",
                "left_pinky": "left_wrist",
                "left_index": "left_wrist",
                "left_thumb": "left_wrist",
                "left_hip": PELVIS,
                "left_knee": "left_hip",
                "left_ankle": "left_knee",
                "left_heel": "left_ankle",
                "left_foot_index": "left_ankle",
                "left_big_toe": "left_ankle",
                "left_small_toe": "left_ankle",
            },
            ("left_", "right_"),
        ),
    },
)

# Plug-in-Gait reports surface markers: the hip pivot is approximated by the
# same-side ASIS/PSIS midpoint and the shoulder pivot by the upper-arm marker.
_PLUG_IN_GAIT_MODEL = BodyModel(
    centres={
        PELVIS: ("LASI", "RASI", "LPSI", "RPSI"),
        _THORAX: ("LASI", "RASI", "LPSI", "RPSI"),
        "L_hip_centre": ("LASI", "LPSI"),
        "R_hip_centre": ("RASI", "RPSI"),
    },
    parents={
        _THORAX: PELVIS,
        "C7": _THORAX,
        "CLAV": _THORAX,
        "STRN": _THORAX,
        "T10": _THORAX,
        "HEAD": "C7",
        **_mirrored(
            {
                "LASI": PELVIS,
                "LPSI": PELVIS,
                "LUPA": _THORAX,
                # LUPB is an upper-arm marker like LUPA, so it must ride the
                # shoulder pivot, not stay pinned to the thorax (#17492).
                "LUPB": "LUPA",
                "LELB": "LUPA",
                "LFRM": "LELB",
                "LWRA": "LELB",
                "LWRB": "LELB",
                "LFIN": "LWRA",
                "LTHB": "LWRA",
                "L_hip_centre": PELVIS,
                "LTHI": "L_hip_centre",
                "LKNE": "L_hip_centre",
                "LTIB": "LKNE",
                "LANK": "LKNE",
                "LHEE": "LANK",
                "LTOE": "LANK",
            },
            ("L", "R"),
        ),
    },
)


def _surface_model(
    anterior: str, posterior: str, branches: dict[str, str]
) -> BodyModel:
    """Use the four pelvic sites and each side's midpoint as hip proxies."""
    sites = tuple(f"{side}{label}" for side in "LR" for label in (anterior, posterior))
    centres = {PELVIS: sites, _THORAX: sites}
    parents = {_THORAX: PELVIS, **branches}
    for side in "LR":
        hip = f"{side}_hip_centre"
        centres[hip] = (f"{side}{anterior}", f"{side}{posterior}")
        parents[hip] = PELVIS
        for site in centres[hip]:
            parents[site] = PELVIS
    return BodyModel(centres, parents)


def _vicon_model() -> BodyModel:
    """Reuse the shared Plug-in-Gait limb chains with Vicon head and pelvis sites."""
    shared = _PLUG_IN_GAIT_MODEL.parents
    branches = {
        site: shared[site] for site in VICON_FULL_BODY.markers if site in shared
    }
    return _surface_model(".ASIS", ".PSIS", {**branches, "FHD": "C7", "BHD": "C7"})


def _ior_model() -> BodyModel:
    """Attach each thigh and shank cluster to its proximal pivot."""
    branches = {
        site: _THORAX
        for site, segment in IOR.marker_to_segment.items()
        if segment in {"neck", "torso"}
    }
    leg = {
        "L_KNEE": "L_hip_centre",
        "L_ANKLE": "L_KNEE",
        "L_HEEL": "L_ANKLE",
        "L_TOE": "L_ANKLE",
    }
    for index in range(1, 4):
        leg[f"L_THIGH{index}"] = "L_hip_centre"
        leg[f"L_SHANK{index}"] = "L_KNEE"
    branches.update(_mirrored(leg, ("L", "R")))
    return _surface_model("_ASIAS", "_AISPS", branches)


def _add_paired_pivot(
    centres: dict[str, tuple[str, ...]],
    parents: dict[str, str],
    pivot: str,
    parent: str,
    sites: tuple[str, str],
) -> None:
    """Attach both sites to their virtual midpoint in the kinematic chain."""
    centres[pivot] = sites
    parents[pivot] = parent
    for site in sites:
        parents[site] = pivot


def _theia_model() -> BodyModel:
    """Locate Theia elbow, wrist, knee and ankle pivots at paired-site means."""
    sites = ("Pelvis_Front", "Pelvis_Back", "Pelvis_Left", "Pelvis_Right")
    centres: dict[str, tuple[str, ...]] = {PELVIS: sites, _THORAX: sites}
    parents = {
        **dict.fromkeys(sites, PELVIS),
        _THORAX: PELVIS,
        "Spine_1": PELVIS,
        "Spine_7": _THORAX,
        "Sternum": _THORAX,
        "Head_Top": "Spine_7",
        "Head_Back": "Spine_7",
    }
    for side in ("Left", "Right"):
        shoulder, hip = f"{side}_Shoulder", f"{side}_Hip_Prox"
        parents[shoulder] = _THORAX
        parents[hip] = PELVIS
        elbow, wrist, knee, ankle = (
            f"_{side}_{joint}" for joint in ("Elbow", "Wrist", "Knee", "Ankle")
        )
        for pivot, parent, a, b in (
            (elbow, shoulder, "Elbow_Lat", "Elbow_Med"),
            (wrist, elbow, "Wrist_Rad", "Wrist_Uln"),
            (knee, hip, "Knee_Prox", "Knee_Dist"),
            (ankle, knee, "Ankle_Prox", "Ankle_Dist"),
        ):
            _add_paired_pivot(
                centres, parents, pivot, parent, (f"{side}_{a}", f"{side}_{b}")
            )
        parents[f"{side}_Hand"] = wrist
        parents[f"{side}_Heel"] = ankle
        parents[f"{side}_Toe"] = ankle
    return BodyModel(centres, parents)


def _opencap_model() -> BodyModel:
    """Use reported hip centres and paired sites for elbow, knee and ankle pivots."""
    hips = ("LHJC_study", "RHJC_study")
    centres: dict[str, tuple[str, ...]] = {PELVIS: hips, _THORAX: hips}
    parents = {_THORAX: PELVIS, "C7_study": _THORAX}
    for side, hip in zip(("L", "r"), hips, strict=True):
        shoulder = f"{side}_shoulder_study"
        parents[hip] = PELVIS
        parents[shoulder] = _THORAX
        parents[f"{side}.ASIS_study"] = PELVIS
        parents[f"{side}.PSIS_study"] = PELVIS

        elbow, knee, ankle = (
            f"_{side}_{joint}" for joint in ("elbow", "knee", "ankle")
        )
        for pivot, parent, lateral, medial in (
            (elbow, shoulder, "lelbow", "melbow"),
            (knee, hip, "knee", "mknee"),
            (ankle, knee, "ankle", "mankle"),
        ):
            _add_paired_pivot(
                centres,
                parents,
                pivot,
                parent,
                (f"{side}_{lateral}_study", f"{side}_{medial}_study"),
            )
        for site in ("lwrist", "mwrist"):
            parents[f"{side}_{site}_study"] = elbow
        for index in range(1, 4):
            parents[f"{side}_thigh{index}_study"] = hip
            parents[f"{side}_sh{index}_study"] = knee
        for site in ("toe", "5meta", "calc"):
            parents[f"{side}_{site}_study"] = ankle
    return BodyModel(centres, parents)


BODY_MODELS: dict[str, BodyModel] = {
    "coco_17": _KEYPOINT_MODEL,
    "body_25": _KEYPOINT_MODEL,
    "openpose_25": _KEYPOINT_MODEL,
    "mediapipe_33": _KEYPOINT_MODEL,
    "plug-in-gait": _PLUG_IN_GAIT_MODEL,
    OPENCAP_MARKER_SET_NAME.lower(): _opencap_model(),
    VICON_FULL_BODY.name.lower(): _vicon_model(),
    IOR.name.lower(): _ior_model(),
    THEIA.name.lower(): _theia_model(),
}


def _joint_positions(model: BodyModel, frame: MarkerFrame) -> dict[str, np.ndarray]:
    """Locate every modelled joint that ``frame`` observes.

    Iteration follows the model's canonical ``parents`` order, never the
    input marker dict order, so joint/DOF ordering is deterministic for a
    given schema regardless of how the caller built the frame (#17492).
    """
    observed = {
        name: np.array(
            [frame.markers[name].x, frame.markers[name].y, frame.markers[name].z],
            dtype=float,
        )
        for name in model.parents
        if name in frame.markers and not frame.markers[name].occluded
    }
    centres = {
        centre: np.mean([observed[name] for name in sources], axis=0)
        for centre, sources in model.centres.items()
        if all(name in observed for name in sources)
    }
    return {**centres, **observed}


def _nearest_located_parent(
    model: BodyModel, name: str, positions: Mapping[str, np.ndarray]
) -> str | None:
    """Walk up from ``name`` to the first ancestor that has a position."""
    parent = model.parents.get(name)
    while parent is not None and parent not in positions:
        parent = model.parents.get(parent)
    return parent


def build_body_model(markers: MarkerTrajectory, schema: str) -> SkeletonRig:
    """Build an articulated rig for ``markers`` from the ``schema`` body model.

    Args:
        markers: Trajectory whose frame 0 sets the neutral pose. Markers must
            use the schema's canonical names (``left_wrist``, ``RASI``, ...).
        schema: Key of :data:`BODY_MODELS`, case-insensitive.

    Returns:
        A rig with one joint per modelled marker, named after that marker, plus
        virtual joint centres. Markers unknown to the schema or occluded in
        frame 0 are listed in ``metadata["unmodelled_markers"]``.

    Raises:
        TypeError: If ``markers`` is not a ``MarkerTrajectory``.
        ValueError: If the schema has no body model, or frame 0 does not
            observe the markers that locate the pelvis.
    """
    if not isinstance(markers, MarkerTrajectory):
        raise TypeError(
            f"markers must be a MarkerTrajectory, got {type(markers).__name__}"
        )
    model = BODY_MODELS.get(schema.lower())
    if model is None:
        raise ValueError(
            f"No body model for schema {schema!r}. Available: {sorted(BODY_MODELS)}"
        )
    frame = markers.frames[0]
    positions = _joint_positions(model, frame)
    if PELVIS not in positions:
        raise ValueError(
            f"Frame 0 must observe {list(model.centres[PELVIS])} to locate the pelvis"
        )

    parents = {
        name: _nearest_located_parent(model, name, positions) for name in positions
    }
    joints = {
        name: JointDef(
            name=name,
            parent=parent,
            children=[child for child, up in parents.items() if up == name],
            tpose_offset=(
                position if parent is None else position - positions[parent]
            ).tolist(),
            axes=["X", "Y", "Z"],
            semantic_label=name,
        )
        for (name, position), parent in zip(
            positions.items(), parents.values(), strict=True
        )
    }
    return SkeletonRig(
        id=f"{markers.id}-{schema.lower()}-body",
        joints=joints,
        root_joint=PELVIS,
        metadata={
            "body_model_schema": schema.lower(),
            "unmodelled_markers": sorted(set(frame.markers) - set(positions)),
        },
    )
