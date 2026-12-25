"""R11b export-to-gate bridge: sealed build export -> linearised chains.

Connects the sealed Simscape R6 chain build export (#17248) to the
linearised parity gate (#17107) (#16921). The export is a build target,
**not** a native read-back: no Simscape model is built and no MuJoCo is
run here. So the bridge offers only

* a self-consistency check of the export projection against the shared
  :class:`ShaftChain` document (not parity evidence, no gate receipt), and
* the gate's ``SKIPPED_HOST_UNAVAILABLE`` receipt without an R2025b host.

With an R2025b host it fails closed until a native read-back exists.

Linearisation (clamped straight shaft, planar bending about the ``Rx``
bend primitive): DOFs are the per-joint relative bend angles, so
``K``/``C`` are diagonal. Each link is the composite of its solids at
their own placements (the tip link carries the head at the span end,
with the parallel-axis term), giving
``M[i,j] = sum_{k>=max(i,j)} (m_k * r_ki * r_kj + I_k)`` with ``r_ki``
the distance from joint ``i`` to link ``k``'s centre of mass. Tip
deflection is the series-spring deflection under a 1 N transverse tip
load at the span end. Twist DOFs of torsion chains are outside this
planar model.
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.engines.simscape.r11b_linearized_chain_gate_16921 import (
    R11bChainGateReceiptV1,
    R11bChainSpecV1,
    R11bContractError,
    R11bParityTolerancesV1,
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


@dataclass(frozen=True)
class R11bLinearisedChain:
    """Planar linearisation of one projection; not an admissible gate spec."""

    native_body_name: str
    segment_lengths_m: tuple[float, ...]
    segment_masses_kg: tuple[float, ...]
    segment_com_s_m: tuple[float, ...]
    segment_inertias_kgm2: tuple[tuple[float, float, float], ...]
    mass_matrix: np.ndarray
    damping_matrix: np.ndarray
    stiffness_matrix: np.ndarray
    tip_deflection_m: float


@dataclass(frozen=True)
class R11bBuildTargetConsistencyV1:
    """Export-vs-shared-chain agreement; carries no parity verdict."""

    consistent: bool
    param_abs_err: float
    tip_deflection_err_m: float
    freq_rel_err_max: float


def _composite(
    solids: list[tuple[float, float, tuple[float, ...]]],
) -> tuple[float, float, tuple[float, float, float]]:
    """(mass, com station, inertia about com) of ``(mass, station, diag)`` solids.

    Solids are offset along the shaft (``y``) only, so the parallel-axis
    term adds to the transverse ``x`` and ``z`` inertias.
    """
    mass = sum(m for m, _s, _d in solids)
    com = sum(m * s for m, s, _d in solids) / mass
    spread = sum(m * (s - com) ** 2 for m, s, _d in solids)
    ix, iy, iz = (sum(d[a] for _m, _s, d in solids) for a in range(3))
    return mass, com, (ix + spread, iy, iz + spread)


def _linearised(
    bounds_m: list[tuple[float, float]],
    springs: list[float],
    dampings: list[float],
    links: list[list[tuple[float, float, tuple[float, ...]]]],
    native_body_name: str,
) -> R11bLinearisedChain:
    """Return the clamped planar chain linearisation of ``links``."""
    n = len(bounds_m)
    joint_s = [lo for lo, _hi in bounds_m]
    tip_s = bounds_m[-1][1]
    masses, com_s, inertias = zip(*map(_composite, links), strict=True)
    mass = np.zeros((n, n))
    for k in range(n):
        for i in range(k + 1):
            for j in range(k + 1):
                mass[i, j] += (
                    masses[k] * (com_s[k] - joint_s[i]) * (com_s[k] - joint_s[j])
                    + inertias[k][_BEND_AXIS_INDEX]
                )
    tip = sum((tip_s - s) ** 2 / k for s, k in zip(joint_s, springs, strict=True))
    damp, stiff = np.diag(dampings), np.diag(springs)
    for matrix in (mass, damp, stiff):
        matrix.flags.writeable = False
    return R11bLinearisedChain(
        native_body_name=native_body_name,
        segment_lengths_m=tuple(hi - lo for lo, hi in bounds_m),
        segment_masses_kg=masses,
        segment_com_s_m=com_s,
        segment_inertias_kgm2=inertias,
        mass_matrix=mass,
        damping_matrix=damp,
        stiffness_matrix=stiff,
        tip_deflection_m=float(tip),
    )


def _reference_spec(side: R11bLinearisedChain, frame_id: str) -> R11bChainSpecV1:
    """The shared-chain reference as a gate spec (never a Simscape one)."""
    return R11bChainSpecV1(
        engine_id="mujoco",
        frame_id=frame_id,
        units="SI",
        matlab_release=None,
        native_body_name=side.native_body_name,
        reconciled_r6_revolute_chain=True,
        segment_lengths_m=side.segment_lengths_m,
        segment_masses_kg=side.segment_masses_kg,
        segment_inertias_kgm2=tuple(
            ((d[0], 0.0, 0.0), (0.0, d[1], 0.0), (0.0, 0.0, d[2]))
            for d in side.segment_inertias_kgm2
        ),
        joint_axes=(BEND_AXIS,) * len(side.segment_lengths_m),
        mass_matrix=side.mass_matrix,
        damping_matrix=side.damping_matrix,
        stiffness_matrix=side.stiffness_matrix,
        tip_deflection_m=side.tip_deflection_m,
    )


def _bend_primitive(joint: dict[str, Any], index: int) -> dict[str, Any]:
    for prim in joint["primitives"]:
        if prim["kind"] == BEND_PRIMITIVE_KIND:
            return prim
    raise R11bBridgeContractError(
        f"joint {index} has no {BEND_PRIMITIVE_KIND} bend primitive",
        [p.get("kind") for p in joint["primitives"]],
    )


def _export_side(payload: dict[str, Any]) -> R11bLinearisedChain:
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
    springs, dampings, links = [], [], []
    for i, (link, joint) in enumerate(
        zip(payload["links"], payload["joints"], strict=True)
    ):
        prim = _bend_primitive(joint, i)
        springs.append(float(prim["stiffness_n_m_rad"]))
        dampings.append(float(prim["damping_n_m_s_rad"]))
        links.append(
            [
                (
                    float(s["mass_kg"]),
                    span + float(s["origin_m"][1]) + float(s["com_m"][1]),
                    tuple(float(v) for v in s["inertia_com_diag_kg_m2"]),
                )
                for s in link["solids"]
            ]
        )
    return _linearised(
        bounds, springs, dampings, links, str(payload["links"][-1]["frame"])
    )


def _shared_side(chain: ShaftChain) -> R11bLinearisedChain:
    """Project the shared chain document (never the export payload)."""
    document = clamped_shaft_document(chain)
    links = [
        [
            (
                float(s["mass_kg"]),
                chain.span_m + float(s["placement"][1][3]) + float(s["com_m"][1]),
                tuple(float(s["inertia_com_kg_m2"][a][a]) for a in range(3)),
            )
            for s in body["solids"]
        ]
        for body in document["bodies"][2:]
    ]
    return _linearised(
        [(float(lo), float(hi)) for lo, hi in chain.link_bounds_m],
        [float(k) for k in chain.bend_stiffness],
        [chain.damping_beta_s * float(k) for k in chain.bend_stiffness],
        links,
        str(document["bodies"][-1]["name"]),
    )


def linearise_r11b_export(
    payload: dict[str, Any], *, chain: ShaftChain
) -> tuple[R11bLinearisedChain, R11bLinearisedChain]:
    """Return (build target, shared reference) linearisations of one chain.

    Precondition: ``chain`` is exactly a shared :class:`ShaftChain` and
    ``payload`` is its sealed export (recomputed and verified here, so a
    forged-and-resealed payload raises before anything is built).
    Postcondition: neither result is a Simscape gate spec.
    """
    if type(chain) is not ShaftChain:
        raise R11bBridgeContractError(
            "chain needs the shared ShaftChain type", type(chain).__name__
        )
    verify_r11b_export_record(payload, chain=chain)
    return _export_side(payload), _shared_side(chain)


def _modes_hz(side: R11bLinearisedChain) -> np.ndarray:
    squared = np.linalg.eigvals(
        np.linalg.solve(side.mass_matrix, side.stiffness_matrix)
    ).real
    return np.sort(np.sqrt(squared)) / (2.0 * np.pi)


def check_r11b_build_target_consistency(
    payload: dict[str, Any], *, chain: ShaftChain
) -> R11bBuildTargetConsistencyV1:
    """Self-consistency of the export against the shared chain at the R6 floors.

    Both sides derive from the same shared document, so this is not engine
    parity and says nothing about a native Simscape model.
    """
    target, shared = linearise_r11b_export(payload, chain=chain)
    fields = (
        "segment_lengths_m",
        "segment_masses_kg",
        "segment_inertias_kgm2",
        "mass_matrix",
        "damping_matrix",
        "stiffness_matrix",
    )
    param = max(
        float(np.max(np.abs(np.subtract(getattr(target, f), getattr(shared, f)))))
        for f in fields
    )
    tip = abs(target.tip_deflection_m - shared.tip_deflection_m)
    modes, ref_modes = _modes_hz(target)[:2], _modes_hz(shared)[:2]
    freq = float(np.max(np.abs(modes - ref_modes) / ref_modes))
    tol = R11bParityTolerancesV1()
    consistent = (
        param <= tol.max_param_ident_abs
        and tip <= tol.max_tip_deflection_err_m
        and freq <= tol.max_freq_rel_err
    )
    return R11bBuildTargetConsistencyV1(consistent, param, tip, freq)


def evaluate_r11b_export_gate(
    payload: dict[str, Any],
    *,
    chain: ShaftChain,
    host_r2025b_available: bool,
) -> R11bChainGateReceiptV1:
    """Return the gate's SKIPPED receipt; fail closed on an R2025b host.

    Raises:
        R11bBridgeContractError: ``host_r2025b_available`` is true. No native
            read-back artifact exists, and a build target is not one.
    """
    if type(host_r2025b_available) is not bool:
        raise R11bBridgeContractError(
            "host_r2025b_available needs a plain bool", host_r2025b_available
        )
    _target, shared = linearise_r11b_export(payload, chain=chain)
    if host_r2025b_available:
        raise R11bBridgeContractError(
            "no native R2025b read-back artifact: the build export cannot be "
            "admitted as Simscape evidence"
        )
    return evaluate_r11b_simscape_chain_gate(
        None,
        _reference_spec(shared, str(payload["frame_id"])),
        host_r2025b_available=False,
    )
