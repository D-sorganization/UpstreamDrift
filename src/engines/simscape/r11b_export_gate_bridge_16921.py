"""R11b export-to-gate bridge: sealed build export -> linearised gate specs.

Connects the sealed Simscape R6 chain build export (#17248) to the
linearised parity gate (#17107) (#16921). The Simscape spec is projected
only from the verified export payload (the artifact an R2025b read-back
must reproduce); the MuJoCo reference spec is projected only from the
shared :class:`ShaftChain` document. The gate then compares the two
independent projections at the unloosened R6 floors.

Linearisation (clamped straight shaft, planar bending about the ``Rx``
bend primitive, midpoint lumping per the chain record): DOFs are the
per-joint relative bend angles, so ``K``/``C`` are diagonal spring /
stiffness-proportional damper matrices. Segment absolute angle is the
cumulative sum of joint angles up to that segment, giving
``M[i,j] = sum_{k>=max(i,j)} (m_k * r_ki * r_kj + I_k)`` with ``r_ki``
the distance from joint ``i`` to segment ``k``'s midpoint. Tip
deflection is the series-spring deflection under a 1 N transverse tip
load at the span end. Twist DOFs of torsion chains are outside this
planar gate. Carries no verdict of its own: ``evaluate_...`` delegates
to the gate, which stays ``SKIPPED_HOST_UNAVAILABLE`` without an
R2025b host.
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.engines.simscape.r11b_linearized_chain_gate_16921 import (
    R11bChainGateReceiptV1,
    R11bChainSpecV1,
    R11bContractError,
    evaluate_r11b_simscape_chain_gate,
)
from src.engines.simscape.r11b_shaft_chain_export_16921 import (
    verify_r11b_export_record,
)
from src.shared.python.motion_matching.club_shaft_chain import (
    ShaftChain,
    clamped_shaft_document,
)

BEND_PRIMITIVE_KIND = "Rx"
BEND_AXIS = (1.0, 0.0, 0.0)
_BEND_AXIS_INDEX = 0


class R11bBridgeContractError(R11bContractError):
    """Fail-closed error for inputs that never reach the gate."""


def _linearised(
    bounds_m: list[tuple[float, float]],
    springs: list[float],
    dampings: list[float],
    masses: list[float],
    bend_inertias: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (M, C, K, tip) for the clamped planar chain linearisation."""
    n = len(bounds_m)
    joint_s = [lo for lo, _hi in bounds_m]
    com_s = [(lo + hi) / 2.0 for lo, hi in bounds_m]
    tip_s = bounds_m[-1][1]
    mass = np.zeros((n, n))
    for k in range(n):
        for i in range(k + 1):
            for j in range(k + 1):
                mass[i, j] += (
                    masses[k] * (com_s[k] - joint_s[i]) * (com_s[k] - joint_s[j])
                    + bend_inertias[k]
                )
    tip = sum((tip_s - s) ** 2 / k for s, k in zip(joint_s, springs, strict=True))
    return (
        mass,
        np.diag(dampings),
        np.diag(springs),
        float(tip),
    )


def _spec(
    engine_id: str,
    payload_frame: str,
    native_body_name: str,
    bounds_m: list[tuple[float, float]],
    springs: list[float],
    dampings: list[float],
    masses: list[float],
    inertias: list[tuple[float, float, float]],
) -> R11bChainSpecV1:
    bend_inertias = [diag[_BEND_AXIS_INDEX] for diag in inertias]
    mass, damp, stiff, tip = _linearised(
        bounds_m, springs, dampings, masses, bend_inertias
    )
    return R11bChainSpecV1(
        engine_id=engine_id,
        frame_id=payload_frame,
        units="SI",
        matlab_release="R2025b" if engine_id == "simscape" else None,
        native_body_name=native_body_name,
        reconciled_r6_revolute_chain=True,
        segment_lengths_m=tuple(hi - lo for lo, hi in bounds_m),
        segment_masses_kg=tuple(masses),
        segment_inertias_kgm2=tuple(
            ((d[0], 0.0, 0.0), (0.0, d[1], 0.0), (0.0, 0.0, d[2])) for d in inertias
        ),
        joint_axes=(BEND_AXIS,) * len(bounds_m),
        mass_matrix=mass,
        damping_matrix=damp,
        stiffness_matrix=stiff,
        tip_deflection_m=tip,
    )


def _bend_primitive(joint: dict[str, Any], index: int) -> dict[str, Any]:
    for prim in joint["primitives"]:
        if prim["kind"] == BEND_PRIMITIVE_KIND:
            return prim
    raise R11bBridgeContractError(
        f"joint {index} has no {BEND_PRIMITIVE_KIND} bend primitive",
        [p.get("kind") for p in joint["primitives"]],
    )


def _simscape_side(payload: dict[str, Any]) -> dict[str, Any]:
    """Project the verified export payload (segment bounds along the shaft)."""
    span = float(payload["span_m"])
    joint_s = [span + float(j["origin_m"][1]) for j in payload["joints"]]
    bounds = [
        (joint_s[i], joint_s[i + 1] if i + 1 < len(joint_s) else span)
        for i in range(len(joint_s))
    ]
    if any(hi <= lo for lo, hi in bounds) or bounds[0][0] <= 0.0:
        raise R11bBridgeContractError(
            "export joint origins do not increase along the shaft", joint_s
        )
    springs, dampings, masses, inertias = [], [], [], []
    for i, (link, joint) in enumerate(
        zip(payload["links"], payload["joints"], strict=True)
    ):
        prim = _bend_primitive(joint, i)
        springs.append(float(prim["stiffness_n_m_rad"]))
        dampings.append(float(prim["damping_n_m_s_rad"]))
        masses.append(sum(float(s["mass_kg"]) for s in link["solids"]))
        inertias.append(
            tuple(
                sum(float(s["inertia_com_diag_kg_m2"][a]) for s in link["solids"])
                for a in range(3)
            )
        )
    return {
        "bounds": bounds,
        "springs": springs,
        "dampings": dampings,
        "masses": masses,
        "inertias": inertias,
        "native_body_name": str(payload["links"][-1]["frame"]),
    }


def _mujoco_side(chain: ShaftChain) -> dict[str, Any]:
    """Project the shared chain document (never the export payload)."""
    document = clamped_shaft_document(chain)
    masses, inertias = [], []
    for body in document["bodies"][2:]:
        masses.append(sum(float(s["mass_kg"]) for s in body["solids"]))
        inertias.append(
            tuple(
                sum(float(s["inertia_com_kg_m2"][a][a]) for s in body["solids"])
                for a in range(3)
            )
        )
    return {
        "bounds": [(float(lo), float(hi)) for lo, hi in chain.link_bounds_m],
        "springs": [float(k) for k in chain.bend_stiffness],
        "dampings": [chain.damping_beta_s * float(k) for k in chain.bend_stiffness],
        "masses": masses,
        "inertias": inertias,
        "native_body_name": str(document["bodies"][-1]["name"]),
    }


def linearised_specs_from_r11b_export(
    payload: dict[str, Any], *, chain: ShaftChain
) -> tuple[R11bChainSpecV1, R11bChainSpecV1]:
    """Return (simscape, mujoco) linearised gate specs for one shared chain.

    Precondition: ``chain`` is exactly a shared :class:`ShaftChain` and
    ``payload`` is its sealed export (recomputed and verified here, so a
    forged-and-resealed payload raises before any spec is built).
    Postcondition: both specs describe the same clamped planar bend
    chain via independent projections of the one shared spec.
    """
    if type(chain) is not ShaftChain:
        raise R11bBridgeContractError(
            "chain needs the shared ShaftChain type", type(chain).__name__
        )
    verify_r11b_export_record(payload, chain=chain)
    simscape = _simscape_side(payload)
    mujoco = _mujoco_side(chain)
    frame_id = str(payload["frame_id"])
    return (
        _spec(
            "simscape",
            frame_id,
            simscape["native_body_name"],
            simscape["bounds"],
            simscape["springs"],
            simscape["dampings"],
            simscape["masses"],
            simscape["inertias"],
        ),
        _spec(
            "mujoco",
            frame_id,
            mujoco["native_body_name"],
            mujoco["bounds"],
            mujoco["springs"],
            mujoco["dampings"],
            mujoco["masses"],
            mujoco["inertias"],
        ),
    )


def evaluate_r11b_export_gate(
    payload: dict[str, Any],
    *,
    chain: ShaftChain,
    host_r2025b_available: bool,
) -> R11bChainGateReceiptV1:
    """Gate the export's linearised chain against the MuJoCo reference.

    Delegates the verdict (and its SHA-256 sealed receipt) to
    :func:`evaluate_r11b_simscape_chain_gate`; the bridge adds no
    tolerance of its own.
    """
    if type(host_r2025b_available) is not bool:
        raise R11bBridgeContractError(
            "host_r2025b_available needs a plain bool", host_r2025b_available
        )
    simscape, mujoco = linearised_specs_from_r11b_export(payload, chain=chain)
    # Without an R2025b host there is no native read-back to admit, so the
    # gate sees no Simscape chain and reports SKIPPED_HOST_UNAVAILABLE
    # (the gate's own tri-state contract); the payload alone is a build
    # target, not host evidence.
    return evaluate_r11b_simscape_chain_gate(
        simscape if host_r2025b_available else None,
        mujoco,
        host_r2025b_available=host_r2025b_available,
    )
