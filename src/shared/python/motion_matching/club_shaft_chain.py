"""Flexible golf shaft as a discretised rigid-link chain (R6, #12686).

The club of the full-body specification is one rigid body by default
(``club.shaft.model = "rigid"``). :func:`apply_shaft_chain` replaces its
exposed shaft (grip end to head) by ``N`` rigid links joined by spring-damper
joints: two bending axes per joint and optional torsion. This module is
engine-neutral: it writes only specification bodies, joints and per-primitive
spring constants, so the MuJoCo export (``native_mjcf``), the OpenSim export
(``full_body_osim``, ``SpringGeneralizedForce``; MyoSuite loads the MuJoCo
export) and the later Drake, Pinocchio and Simscape ports (R11) read the same
numbers.

Profile (owner decision, #12686): a generic STIFF flex, flagged
``default_not_measured``. The section is a tapered tube whose wall thickens
toward the tip so the linear density stays the club's (shaft mass over the
exposed span, which keeps the chain's mass identical to the rigid club). The
modulus is calibrated so the clamped shaft plus head vibrates at the
``SHAFT_FLEX_DATA`` frequency of the flex (STIFF: 258 cpm) in the standard
5 in butt clamp. The stations are the vendored Tools ``ShaftStation`` records.

Lumping rule (midpoint): the exposed span ``L`` is cut into ``N`` equal
segments ``ds = L / N``; joint ``i`` sits at the segment midpoint
``s_i = (i + 1/2) ds`` measured from the grip end, with bending stiffness
``k_i = EI(s_i) / ds`` (and ``GJ(s_i) / ds`` in torsion). The beam compliance
``int (L - s)^2 / EI ds`` is then integrated by the midpoint rule (second
order in ``ds``). Link ``i`` is the shaft piece between joints ``i`` and
``i + 1`` (the last link ends at the tip and carries the head); the piece
from the grip end to joint 0 stays on the club body. The rigid solid rod is
partitioned exactly, so mass, centre of mass and inertia equal the rigid
club's. Joint damping is stiffness proportional, ``c_i = beta k_i`` with
``beta = 2 zeta / omega_1``, ``omega_1`` the FEM first bending frequency of
the grip-clamped span with the head.

Lumping rule (``tip_slope_exact``, option ``lumping``, #15150 C14): the
joints stay at the segment midpoints but each compliance is chosen so a static
tip load gives the continuum tip slope exactly at the same ``N``. For a
cantilever with tip load ``P`` the slope is ``P int_0^L (L - s)/EI(s) ds``;
joint ``i`` carries the moment ``P (L - s_i)`` and turns by ``P (L - s_i)/k_i``.
Equating segment by segment gives ``1/k_i = [int_seg_i (L - s)/EI ds] /
(L - s_i)`` and the sum over the joints is the exact slope (``L - s_i > 0``
because ``s_i`` is a midpoint). In torsion the twist under a tip torque ``T``
is ``T int_0^L ds/GJ``, so ``1/k_i = int_seg_i ds/GJ`` is exact. The integrals
use ``LUMPING_QUADRATURE_POINTS`` Gauss-Legendre points on every piece between
the segment edges and the profile stations (the profile is piecewise linear,
so each piece of ``1/EI`` is smooth). Tip deflection is not made exact by this
rule. ``midpoint`` stays the default so existing bundles are unchanged.

Torque rating (option ``torque_rating_deg``, #15150 C17): by default the
torsion springs come from the bending calibration through the isotropic
``G = E / 2(1 + nu)``, so twist is tied to flex. Shafts are sold with an
independent torque rating, the twist in degrees under 1 ft lbf
(``TORQUE_RATING_TEST_N_M``). With a rating the springs are scaled by one
common factor so ``T sum_i 1/k_i`` equals the rating over the flexible span:
the ``GJ`` distribution along the shaft is kept, bending is untouched, and
the rating holds whatever the flex or ``stiffness_scale``. The span is the
exposed shaft from the grip end, not the butt clamp of a rating bench.

Frames: every link body uses the club body frame (shaft along ``-y`` from the
head to the grip, origin at the head); at zero deflection all link frames
coincide with the club frame, so solid and frame placements keep their rigid
values. Joint ``i`` has its base and follower at the joint point; the
primitives are ``Rx`` and ``Rz`` (bending about the club ``x`` and ``z``
axes) and ``Ry`` (torsion about the shaft). The ``Clubhead`` frame moves to
the tip link, so head markers and the face centre follow the deflected head.

Sources: Milne & Davis (1992), J. Biomech. 25(9):975-983 and MacKenzie &
Sprigings (2009), Proc. IMechE P 223:13-19 (role of shaft flexibility; no
numbers taken from them); MuJoCo XML reference, joint ``stiffness``,
``springref`` and ``damping``.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.motion_matching.club_models import (
    CLUB_BODY_SUFFIX,
    HEAD_HEIGHT_M,
    ClubSpec,
    _placement,
    _rod_inertia,
    club_solids,
)

SHAFT_MODELS: tuple[str, ...] = ("rigid", "chain")
DEFAULT_SHAFT_MODEL = "rigid"
#: Lumping rules of ``build_shaft_chain`` (``midpoint`` is the default).
LUMPING_RULES: tuple[str, ...] = ("midpoint", "tip_slope_exact")
DEFAULT_LUMPING = "midpoint"
#: Torque of the shaft torque-rating test: 1 ft lbf at the tip (#15150 C17).
TORQUE_RATING_TEST_N_M = 1.3558179483314004
#: Torque ratings ``build_shaft_chain`` accepts (degrees under the test
#: torque): a validity window around the published driver range (roughly
#: 2.5-7 degrees; tour shafts near 3, light senior and ladies shafts near
#: 6-7), not a fitted value.
TORQUE_RATING_RANGE_DEG = (1.0, 12.0)
#: Gauss-Legendre points per smooth piece of the compliance integrals.
LUMPING_QUADRATURE_POINTS = 8
#: Engines whose spec adapters apply the chain's joint springs and pass the
#: chain parity gate (MuJoCo #12686; OpenSim, MyoSuite, Drake and Pinocchio
#: #12691).
CHAIN_ENGINES: frozenset[str] = frozenset(
    {"mujoco", "opensim", "myosuite", "drake", "pinocchio"}
)
PROFILE_STATUS = "default_not_measured"
DEFAULT_FLEX = "Stiff"
#: Links of the default chain: the smallest N whose static tip deflection and
#: first frequency both change by < 1 % from N to 2N (convergence study,
#: #12686). N = 8 would also pass but its stiff damped modes leave the
#: classical RK4 stability region at the 0.125 ms same-input substep.
DEFAULT_LINKS = 4
#: Standard frequency-analyser butt clamp (5 in) used for the CPM calibration.
CPM_CLAMP_M = 0.127
BUTT_DIAMETER_M = 0.0152  # 0.600 in, generic
TIP_DIAMETER_M = {"driver": 0.0084, "iron7": 0.0094}  # 0.335 / 0.370 in
DENSITY_KG_M3 = {"driver": 1750.0, "iron7": 7850.0}  # graphite / steel
POISSON_RATIO = 0.3  # generic isotropic estimate for G = E / 2(1 + nu)
DAMPING_RATIO = 0.02  # ShaftProperties default structural damping
PROFILE_STATIONS = 41
FEM_ELEMENTS = 64
COORDINATE_PREFIX = "shaft"
SOURCES: tuple[str, ...] = (
    "Milne R.D., Davis J.P. (1992) The role of the shaft in the golf swing. "
    "J. Biomech. 25(9):975-983",
    "MacKenzie S.J., Sprigings E.J. (2009) Understanding the role of shaft "
    "stiffness in the golf swing. Proc. IMechE Part P 223:13-19",
    "MuJoCo XML reference: joint stiffness, springref, damping",
)


class ShaftChainUnsupportedError(ValueError):
    """A chain-shaft spec was handed to an engine without chain support."""


@dataclass(frozen=True)
class ShaftChain:
    """Engine-neutral chain parameters (SI units, ``s`` from the grip end).

    ``joint_s_m`` are the joint points, ``link_bounds_m`` each link's shaft
    piece, ``bend_stiffness`` / ``twist_stiffness`` the spring constants
    (N m/rad, ``twist_stiffness`` empty without torsion) and ``damping_beta_s``
    the stiffness-proportional damping factor.
    """

    club: ClubSpec
    n_links: int
    joint_s_m: tuple[float, ...]
    link_bounds_m: tuple[tuple[float, float], ...]
    bend_stiffness: tuple[float, ...]
    twist_stiffness: tuple[float, ...]
    damping_beta_s: float
    stiffness_scale: float
    record: dict[str, Any]

    def __post_init__(self) -> None:
        n = self.n_links
        if n < 1 or len(self.joint_s_m) != n or len(self.link_bounds_m) != n:
            raise ValueError("a chain needs one joint and one link per segment")
        if len(self.bend_stiffness) != n or len(self.twist_stiffness) not in (0, n):
            raise ValueError("one bending (and optional torsion) spring per joint")
        springs = (*self.bend_stiffness, *self.twist_stiffness)
        if not all(math.isfinite(k) and k > 0 for k in springs):
            raise ValueError("spring constants must be finite and positive")
        if not (math.isfinite(self.damping_beta_s) and self.damping_beta_s >= 0):
            raise ValueError("damping factor must be finite and >= 0")

    @property
    def span_m(self) -> float:
        """Flexible span: club length less the rigid grip length, in metres."""
        return self.club.length_m - self.club.grip_length_m

    @property
    def torsion(self) -> bool:
        """Whether the chain carries torsion springs (a non-empty twist set)."""
        return bool(self.twist_stiffness)

    def coordinates(self) -> tuple[str, ...]:
        """Chain coordinate names in spec order (appended after the body's)."""
        return tuple(
            c for i in range(self.n_links) for c in _joint_coordinates(self, i)
        )


def _joint_coordinates(chain: ShaftChain, i: int) -> tuple[str, ...]:
    names = (f"{COORDINATE_PREFIX}_bend_x_{i}", f"{COORDINATE_PREFIX}_bend_z_{i}")
    return (*names, f"{COORDINATE_PREFIX}_twist_{i}") if chain.torsion else names


# --- generic flex profile ---------------------------------------------------


def flex_frequency_hz(flex: str = DEFAULT_FLEX) -> float:
    """Clamped club frequency of ``flex`` from ``SHAFT_FLEX_DATA`` (cpm / 60)."""
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.club_configurations import (  # noqa: E501
        SHAFT_FLEX_DATA,
    )

    if flex not in SHAFT_FLEX_DATA:
        raise ValueError(f"unknown flex {flex!r}; known {sorted(SHAFT_FLEX_DATA)}")
    return float(SHAFT_FLEX_DATA[flex]["stiffness_cpm"]) / 60.0


def flex_ratings() -> tuple[str, ...]:
    """The ``SHAFT_FLEX_DATA`` ratings, most flexible (lowest cpm) first."""
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.club_configurations import (  # noqa: E501
        SHAFT_FLEX_DATA,
    )

    return tuple(sorted(SHAFT_FLEX_DATA, key=flex_frequency_hz))


# --- chain options (#15150 Track C1) -------------------------------------------

#: ``build_shaft_chain`` keywords a spec or bundle build may set, with the
#: command-line flag that sets each one.
SHAFT_OPTION_FLAGS: dict[str, str] = {
    "flex": "--shaft-flex",
    "stiffness_scale": "--shaft-stiffness-scale",
    "n_links": "--shaft-links",
    "lumping": "--shaft-lumping",
    "torque_rating_deg": "--shaft-torque-rating",
}


def checked_shaft_options(
    model: str, options: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The ``build_shaft_chain`` keywords of ``options`` for ``model``.

    Precondition: the keys are ``SHAFT_OPTION_FLAGS`` keys and a non-empty
    ``options`` goes with the ``"chain"`` model. Postcondition: an empty or
    ``None`` ``options`` gives ``{}`` (the default chain); values are checked
    by ``build_shaft_chain``.

    Raises:
        ValueError: an unknown key, or options for a rigid club.
    """
    chosen = dict(options or {})
    unknown = sorted(set(chosen) - set(SHAFT_OPTION_FLAGS))
    if unknown:
        raise ValueError(f"unknown shaft options {unknown}; known {SHAFT_OPTION_FLAGS}")
    if chosen and model != "chain":
        flags = [SHAFT_OPTION_FLAGS[k] for k in chosen]
        raise ValueError(f"{flags} need the chain shaft model, not {model!r}")
    return chosen


def add_shaft_arguments(parser: Any) -> None:
    """Add the chain flex, stiffness scale, link and lumping flags to ``parser``.

    Every flag defaults to ``None`` (not given), so a command line without
    them builds the default chain.
    """
    settings: dict[str, dict[str, Any]] = {
        "flex": {"choices": flex_ratings(), "help": "chain flex rating"},
        "stiffness_scale": {"type": float, "help": "multiplies every chain spring"},
        "n_links": {"type": int, "help": f"chain links (default {DEFAULT_LINKS})"},
        "lumping": {
            "choices": LUMPING_RULES,
            "help": f"spring lumping rule (default {DEFAULT_LUMPING})",
        },
        "torque_rating_deg": {
            "type": float,
            "help": "shaft torque rating, degrees under 1 ft lbf (adds torsion)",
        },
    }
    for key, flag in SHAFT_OPTION_FLAGS.items():
        parser.add_argument(flag, dest=f"shaft_{key}", default=None, **settings[key])


def shaft_options(args: Any) -> dict[str, Any]:
    """The shaft options given on a command line parsed with
    :func:`add_shaft_arguments` (flags left out are not included)."""
    values = {k: getattr(args, f"shaft_{k}") for k in SHAFT_OPTION_FLAGS}
    return {k: v for k, v in values.items() if v is not None}


def tube_properties(club: ClubSpec, start_m: float, youngs_modulus: float) -> Any:
    """Constant-area tapered tube from ``start_m`` (from the butt) to the tip.

    Outer diameter tapers linearly from the butt to the tip over the full club
    length; the wall makes the section area ``A = m_shaft / (L_span rho)`` at
    every station, so the linear density is the club's. Returns the physics
    package ``ShaftProperties`` (station 0 at ``start_m``, the clamp).
    """
    from src.shared.python.physics.flexible_shaft import ShaftProperties

    if club.name not in TIP_DIAMETER_M:
        raise ValueError(f"no generic shaft geometry for club {club.name!r}")
    rho = DENSITY_KG_M3[club.name]
    area = club.shaft_mass_kg / ((club.length_m - club.grip_length_m) * rho)
    s = np.linspace(start_m, club.length_m, PROFILE_STATIONS)
    diameter = BUTT_DIAMETER_M + (TIP_DIAMETER_M[club.name] - BUTT_DIAMETER_M) * (
        s / club.length_m
    )
    wall = (diameter - np.sqrt(diameter**2 - 4.0 * area / math.pi)) / 2.0
    return ShaftProperties(
        length=club.length_m - start_m,
        outer_diameter=diameter,
        wall_thickness=wall,
        station_positions=s - start_m,
        youngs_modulus=float(youngs_modulus),
        density=rho,
        damping_ratio=DAMPING_RATIO,
    )


def clamped_head_frequencies(
    properties: Any,
    club: ClubSpec,
    head_inertia_kg_m2: float = 0.0,
    n_elements: int = FEM_ELEMENTS,
) -> np.ndarray:
    """FEM bending frequencies (Hz, lowest three) of the clamped shaft + head.

    Reuses ``FiniteElementShaftModel`` (Euler-Bernoulli, consistent mass,
    clamped at station 0) and adds the head on the tip node: its mass on the
    tip translation (its centre of mass lies on the shaft line at the tip)
    and ``head_inertia_kg_m2``, its inertia about the bending axis, on the tip
    slope.
    """
    from scipy.linalg import eigh

    from src.shared.python.physics.flexible_shaft import FiniteElementShaftModel

    fem = FiniteElementShaftModel(n_elements)
    fem.initialize(properties)
    mass = fem.M.copy()
    mass[-2, -2] += club.head_mass_kg
    mass[-1, -1] += head_inertia_kg_m2
    eigenvalues = eigh(fem.K, mass, eigvals_only=True)
    return np.sqrt(eigenvalues[:3]) / (2.0 * math.pi)


def fem_tip_deflection(
    properties: Any, force_n: float, n_elements: int = FEM_ELEMENTS
) -> float:
    """FEM static tip deflection (m) of the clamped shaft under a tip load."""
    from src.shared.python.physics.flexible_shaft import FiniteElementShaftModel

    fem = FiniteElementShaftModel(n_elements)
    fem.initialize(properties)
    state = fem.compute_static_solution(properties.length, force_n)
    return float(state.deflections[-1])


def calibrated_modulus_pa(club: ClubSpec, flex: str = DEFAULT_FLEX) -> float:
    """Modulus giving the flex's cpm for the 5 in butt clamp plus head.

    Frequencies scale with ``sqrt(E)`` (stiffness linear in ``E``, mass
    independent of it), so one FEM solve at a trial modulus fixes ``E``.
    """
    trial = 100e9
    f_trial = clamped_head_frequencies(tube_properties(club, CPM_CLAMP_M, trial), club)
    return trial * (flex_frequency_hz(flex) / float(f_trial[0])) ** 2


def span_properties(club: ClubSpec, flex: str = DEFAULT_FLEX) -> Any:
    """Calibrated profile of the exposed span (grip end clamped to the tip)."""
    return tube_properties(club, club.grip_length_m, calibrated_modulus_pa(club, flex))


def station_profile(properties: Any, club: ClubSpec) -> Any:
    """The span profile as vendored Tools ``ShaftStation`` records.

    ``EI`` about both transverse axes is ``E I`` (a round tube), ``GJ`` is
    ``G 2I`` with ``G = E / 2(1 + nu)``; the profile is flagged
    ``default_not_measured`` in its provenance.
    """
    # Canonical spelling only: ``src.shared.python.golf_club`` is a second
    # module tree whose import re-runs Tools' import-time variable registration.
    from shared.python.golf_club.shaft_profile import (
        ShaftProfile,
        ShaftProfileProvenance,
        ShaftStation,
    )
    from src.shared.python.physics.flexible_shaft import (
        compute_EI_profile,
        compute_mass_profile,
    )

    ei = compute_EI_profile(properties)
    shear = properties.youngs_modulus / (2.0 * (1.0 + POISSON_RATIO))
    gj = shear * 2.0 * ei / properties.youngs_modulus
    density = compute_mass_profile(properties)
    stations = tuple(
        ShaftStation(
            position_m=float(s),
            outer_diameter_m=float(d),
            inner_diameter_m=float(d - 2.0 * t),
            linear_density_kg_m=float(rho),
            ei_about_x_n_m2=float(e),
            ei_about_y_n_m2=float(e),
            gj_n_m2=float(g),
            damping_ratio=properties.damping_ratio,
        )
        for s, d, t, rho, e, g in zip(
            properties.station_positions,
            properties.outer_diameter,
            properties.wall_thickness,
            density,
            ei,
            gj,
            strict=True,
        )
    )
    return ShaftProfile(
        shaft_id=f"generic_{club.name}_shaft",
        frame_id="club_span_from_grip_end",
        raw_length_m=properties.length,
        cut_length_m=properties.length,
        tip_trim_m=0.0,
        butt_trim_m=0.0,
        insertion_depth_m=0.0,
        stations=stations,
        provenance=ShaftProfileProvenance(
            source_name=f"generic tapered tube ({PROFILE_STATUS})",
            measurement_method="modulus calibrated to SHAFT_FLEX_DATA cpm (#12686)",
            uncertainty_note="not a measured shaft; capture-club shafts unknown",
        ),
    )


# --- chain parameters --------------------------------------------------------


def _segment_integrals(
    profile: Any, span_m: float, n_links: int, weight: Any, key: str
) -> list[float]:
    """``int_seg weight(s) / key(s) ds`` for each of ``n_links`` equal segments.

    ``key`` names the station attribute (``ei_about_x_n_m2`` or ``gj_n_m2``),
    linearly interpolated by the profile. Every segment is split at the
    profile stations so the integrand is smooth on each piece.
    """
    stations = np.array([st.position_m for st in profile.stations])
    values = np.array([getattr(st, key) for st in profile.stations])
    nodes, weights = np.polynomial.legendre.leggauss(LUMPING_QUADRATURE_POINTS)
    edges = np.linspace(0.0, span_m, n_links + 1)
    result = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        cuts = np.concatenate(([lo], stations[(stations > lo) & (stations < hi)], [hi]))
        total = 0.0
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            s = 0.5 * (b - a) * nodes + 0.5 * (a + b)
            total += (
                0.5
                * (b - a)
                * float(np.sum(weights * weight(s) / np.interp(s, stations, values)))
            )
        result.append(total)
    return result


def _midpoint_springs(
    profile: Any, joints: tuple[float, ...], ds: float
) -> tuple[list[float], list[float]]:
    stations = [profile.station_at(s) for s in joints]
    return (
        [st.ei_about_x_n_m2 / ds for st in stations],
        [st.gj_n_m2 / ds for st in stations],
    )


def _tip_slope_springs(
    profile: Any, joints: tuple[float, ...], span_m: float
) -> tuple[list[float], list[float]]:
    """Springs whose static tip slope and tip twist are the continuum's."""
    n = len(joints)
    bend = _segment_integrals(
        profile, span_m, n, lambda s: span_m - s, "ei_about_x_n_m2"
    )
    twist = _segment_integrals(profile, span_m, n, lambda s: 1.0, "gj_n_m2")
    return (
        [(span_m - s) / c for s, c in zip(joints, bend, strict=True)],
        [1.0 / c for c in twist],
    )


def build_shaft_chain(
    club: ClubSpec,
    n_links: int = DEFAULT_LINKS,
    *,
    flex: str = DEFAULT_FLEX,
    torsion: bool = False,
    stiffness_scale: float = 1.0,
    lumping: str = DEFAULT_LUMPING,
    torque_rating_deg: float | None = None,
) -> ShaftChain:
    """Lump the calibrated profile into ``n_links`` links.

    ``lumping`` is ``"midpoint"`` (``k_i = EI(s_i)/ds``, the default) or
    ``"tip_slope_exact"`` (exact continuum tip slope and twist at the same
    ``n_links``; see the module docstring). ``stiffness_scale`` multiplies
    every spring (the rigid-limit check uses 1e6); damping scales with its
    square root so modal damping ratios stay.

    ``torque_rating_deg`` (#15150 C17) sets the torsion springs from the
    shaft's torque rating instead of the bending flex: the span twists that
    many degrees under :data:`TORQUE_RATING_TEST_N_M`, the springs keep
    their ``GJ`` distribution, and ``stiffness_scale`` no longer applies to
    them. A rating adds the torsion springs (``torsion`` is implied).

    Raises:
        ValueError: ``n_links``, ``stiffness_scale``, ``lumping`` or
            ``torque_rating_deg`` (outside :data:`TORQUE_RATING_RANGE_DEG`)
            invalid.
    """
    if lumping not in LUMPING_RULES:
        raise ValueError(f"unknown lumping {lumping!r}; known {LUMPING_RULES}")
    if isinstance(n_links, bool) or not isinstance(n_links, int) or n_links < 1:
        raise ValueError("n_links must be a positive integer")
    if not (math.isfinite(stiffness_scale) and stiffness_scale > 0):
        raise ValueError("stiffness_scale must be finite and positive")
    if torque_rating_deg is not None:
        low, high = TORQUE_RATING_RANGE_DEG
        if not (math.isfinite(torque_rating_deg) and low <= torque_rating_deg <= high):
            raise ValueError(
                f"torque_rating_deg must be in {TORQUE_RATING_RANGE_DEG}, "
                f"got {torque_rating_deg}"
            )
        torsion = True
    properties = span_properties(club, flex)
    profile = station_profile(properties, club)
    ds = properties.length / n_links
    joints = tuple((i + 0.5) * ds for i in range(n_links))
    if lumping == "midpoint":
        bend_k, twist_k = _midpoint_springs(profile, joints, ds)
    else:
        bend_k, twist_k = _tip_slope_springs(profile, joints, properties.length)
    bend = tuple(stiffness_scale * k for k in bend_k)
    twist = tuple(stiffness_scale * k for k in twist_k) if torsion else ()
    if torque_rating_deg is not None:
        twist = rated_twist_springs(twist_k, torque_rating_deg)
    omega = 2.0 * math.pi * float(clamped_head_frequencies(properties, club)[0])
    beta = 2.0 * DAMPING_RATIO / omega / math.sqrt(stiffness_scale)
    bounds = tuple(
        (s, joints[i + 1] if i + 1 < n_links else properties.length)
        for i, s in enumerate(joints)
    )
    record = _chain_record(
        club, n_links, properties, (flex, torsion, stiffness_scale), lumping
    )
    if torque_rating_deg is not None:  # the default record stays byte-identical
        record["torque_rating"] = {
            "degrees": torque_rating_deg,
            "test_torque_n_m": TORQUE_RATING_TEST_N_M,
            "rule": "torsion springs scaled so the span twist under the test "
            "torque equals the rating; GJ distribution kept",
        }
    return ShaftChain(
        club, n_links, joints, bounds, bend, twist, beta, stiffness_scale, record
    )


def rated_twist_springs(
    springs: Sequence[float], torque_rating_deg: float
) -> tuple[float, ...]:
    """``springs`` (N m/rad, in series) scaled so the chain twists
    ``torque_rating_deg`` degrees under :data:`TORQUE_RATING_TEST_N_M`.

    Postcondition: ``TORQUE_RATING_TEST_N_M * sum(1/k)`` equals the rating
    in radians and the ratios between the springs are unchanged.

    Raises:
        ValueError: no springs, a non-positive spring or a non-positive rating.
    """
    if not springs or not all(math.isfinite(k) and k > 0 for k in springs):
        raise ValueError("torsion springs must be finite and positive")
    if not (math.isfinite(torque_rating_deg) and torque_rating_deg > 0):
        raise ValueError("torque_rating_deg must be finite and positive")
    twist_rad = TORQUE_RATING_TEST_N_M * sum(1.0 / k for k in springs)
    factor = twist_rad / math.radians(torque_rating_deg)
    return tuple(factor * k for k in springs)


_LUMPING_TEXT = {
    "midpoint": "midpoint joints s_i=(i+1/2)L/N, k_i=EI(s_i)/(L/N), c_i=beta k_i",
    "tip_slope_exact": (
        "midpoint joints s_i=(i+1/2)L/N, 1/k_i=int_seg (L-s)/EI ds/(L-s_i) "
        "(exact tip slope), torsion 1/k_i=int_seg ds/GJ, c_i=beta k_i"
    ),
}


def _chain_record(
    club: ClubSpec,
    n_links: int,
    properties: Any,
    options: tuple[str, bool, float],
    lumping: str = DEFAULT_LUMPING,
) -> dict[str, Any]:
    flex, torsion, scale = options
    record = {
        "model": "chain",
        "n_links": n_links,
        "torsion": torsion,
        "stiffness_scale": scale,
        "flex": flex,
        "flex_cpm": 60.0 * flex_frequency_hz(flex),
        "profile_status": PROFILE_STATUS,
        "profile": {
            "kind": "constant-area tapered tube, linear EI interpolation",
            "youngs_modulus_pa": properties.youngs_modulus,
            "density_kg_m3": properties.density,
            "butt_diameter_m": BUTT_DIAMETER_M,
            "tip_diameter_m": TIP_DIAMETER_M[club.name],
            "cpm_clamp_m": CPM_CLAMP_M,
            "poisson_ratio": POISSON_RATIO,
            "damping_ratio": DAMPING_RATIO,
        },
        "span_m": properties.length,
        "lumping": _LUMPING_TEXT[lumping],
        "axes": "Rx, Rz bending about club x, z; Ry torsion; links in club frame",
        "sources": list(SOURCES),
    }
    if lumping != DEFAULT_LUMPING:  # the default record stays byte-identical
        record["lumping_rule"] = lumping
    return record


# --- specification transform --------------------------------------------------


def shaft_model(spec: Mapping[str, Any]) -> str:
    """``club.shaft.model`` of ``spec``; ``"rigid"`` when the record is absent."""
    shaft = (spec.get("club") or {}).get("shaft")
    model = DEFAULT_SHAFT_MODEL if shaft is None else shaft.get("model")
    if model not in SHAFT_MODELS:
        raise ValueError(f"unknown club.shaft.model {model!r}")
    return str(model)


def checked_stiffness_scale(value: object) -> float:
    """A recorded ``club.shaft.stiffness_scale`` as a finite positive float.

    The one definition the Model Explorer summary and the native viewer
    model card share, so the two surfaces accept and refuse the same values.

    Raises:
        ValueError: ``value`` is a bool, not a real number, too large for a
            float, NaN, infinite, zero or negative.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        kind = type(value).__name__
        raise ValueError(f"club.shaft.stiffness_scale must be a number, got {kind}")
    try:
        scale = float(value)
    except OverflowError as exc:
        raise ValueError("club.shaft.stiffness_scale overflows a float") from exc
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(
            f"club.shaft.stiffness_scale must be finite and positive, got {scale!r}"
        )
    return scale


def checked_flex(value: object) -> str:
    """A recorded ``club.shaft.flex`` as one of :func:`flex_ratings`.

    The one definition the Model Explorer summary and the native viewer
    model card share. The rating is matched ignoring case (a spec spelling
    ``"stiff"`` means ``"Stiff"``) and returned in its canonical spelling,
    the key :func:`flex_frequency_hz` and the chain builder require.

    Raises:
        ValueError: ``value`` is not a string or not a flex rating.
    """
    ratings = flex_ratings()
    if isinstance(value, str):
        for rating in ratings:
            if rating.casefold() == value.casefold():
                return rating
    raise ValueError(f"club.shaft.flex must be one of {ratings}, got {value!r}")


def passive_coordinates(spec: Mapping[str, Any]) -> tuple[str, ...]:
    """Chain coordinates of ``spec`` (unactuated springs); empty when rigid."""
    if shaft_model(spec) == "rigid":
        return ()
    return tuple(spec["club"]["shaft"]["coordinates"])


def require_engine_support(spec: Mapping[str, Any] | bytes, engine: str) -> None:
    """DbC: refuse a chain-shaft spec for an engine that cannot apply it.

    An engine without chain support would replay the shaft joints as free
    or rigid joints; that is a different model, so it is an error, never a
    silent rigid replay.

    Raises:
        ShaftChainUnsupportedError: ``spec`` is a chain spec and ``engine`` is
            not in :data:`CHAIN_ENGINES`.
    """
    document = json.loads(spec) if isinstance(spec, bytes | bytearray) else spec
    if shaft_model(document) == "chain" and engine not in CHAIN_ENGINES:
        raise ShaftChainUnsupportedError(
            f"spec has club.shaft.model='chain' but engine {engine!r} has no "
            f"chain-shaft support (supported: {sorted(CHAIN_ENGINES)}); "
            "refusing a silent rigid replay (#12686)"
        )


def _club_body(document: Mapping[str, Any]) -> dict[str, Any]:
    body = next(
        (b for b in document["bodies"] if b["name"].endswith(CLUB_BODY_SUFFIX)), None
    )
    if body is None:
        raise ValueError("document has no club body")
    return body


def _shaft_piece(
    prefix: str, chain: ShaftChain, bounds: tuple[float, float], label: str
) -> dict[str, Any]:
    """Solid for the rod piece ``bounds`` (from the grip end) of the shaft."""
    start, end = bounds
    length = end - start
    mass = chain.club.shaft_mass_kg * length / chain.span_m
    centre_y = -chain.span_m + 0.5 * (start + end)
    return {
        "name": f"{prefix}/Shaft {label}",
        "mass_kg": mass,
        "placement": _placement((0.0, centre_y, HEAD_HEIGHT_M)),
        "com_m": [0.0, 0.0, 0.0],
        "inertia_com_kg_m2": _rod_inertia(mass, length, chain.club.shaft_radius_m),
    }


def _translation(point_y: float) -> list[list[float]]:
    return _placement((0.0, point_y, HEAD_HEIGHT_M))


def _chain_joint(prefix: str, chain: ShaftChain, i: int, parent: str) -> dict[str, Any]:
    point = _translation(-chain.span_m + chain.joint_s_m[i])
    springs = [chain.bend_stiffness[i], chain.bend_stiffness[i]]
    kinds = ["Rx", "Rz"]
    if chain.torsion:
        springs.append(chain.twist_stiffness[i])
        kinds.append("Ry")
    primitives = [
        {
            "primitive": kind,
            "coordinate": name,
            "stiffness_n_m_rad": k,
            "damping_n_m_s_rad": chain.damping_beta_s * k,
            "springref_rad": 0.0,
        }
        for kind, name, k in zip(
            kinds, _joint_coordinates(chain, i), springs, strict=True
        )
    ]
    return {
        "name": f"{prefix}/Shaft Joint {i}",
        "parent": parent,
        "child": f"{prefix}/Shaft Link {i}",
        "parent_to_base": point,
        "child_to_follower": point,
        "primitives": primitives,
    }


def _check_rigid_club(body: Mapping[str, Any], chain: ShaftChain) -> dict[str, Any]:
    """Precondition: the club body carries ``chain.club``'s rigid solids."""
    expected = {s["name"]: s for s in club_solids(body["name"], chain.club)}
    present = {s["name"]: s for s in body["solids"] if s["name"] in expected}
    if set(present) != set(expected) or any(
        not np.allclose(present[n]["placement"], expected[n]["placement"], atol=1e-12)
        or not math.isclose(
            present[n]["mass_kg"], expected[n]["mass_kg"], abs_tol=1e-15
        )
        for n in expected
    ):
        raise ValueError(f"club body does not carry the rigid {chain.club.name} solids")
    return present


def apply_shaft_chain(document: Mapping[str, Any], chain: ShaftChain) -> dict[str, Any]:
    """Return a copy of ``document`` with the club shaft replaced by ``chain``.

    Preconditions: ``document`` is a rigid-shaft spec whose club body carries
    exactly ``club_solids(prefix, chain.club)`` (``ValueError`` otherwise).
    Postconditions: ``club.shaft.model == "chain"``; the chain bodies and
    joints and their coordinates are appended (spec order unchanged before
    them); total mass, centre of mass and inertia at zero deflection equal
    the rigid club's; the ``Clubhead`` frame is on the tip link.
    """
    if shaft_model(document) != "rigid":
        raise ValueError("document already has a flexible shaft")
    doc = json.loads(json.dumps(document))
    body = _club_body(doc)
    prefix = body["name"]
    rigid = _check_rigid_club(body, chain)
    head, shaft = rigid[f"{prefix}/Clubhead"], rigid[f"{prefix}/Rigid Shaft"]
    root_piece = _shaft_piece(prefix, chain, (0.0, chain.joint_s_m[0]), "Root")
    body["solids"] = [
        s if s is not shaft else root_piece for s in body["solids"] if s is not head
    ]
    parent = prefix
    for i, bounds in enumerate(chain.link_bounds_m):
        link_solids = [_shaft_piece(prefix, chain, bounds, f"Link {i}")]
        if i == chain.n_links - 1:
            link_solids.append(head)
        link: dict[str, Any] = {
            "name": f"{prefix}/Shaft Link {i}",
            "solids": link_solids,
        }
        doc["bodies"].append(link)
        doc["joints"].append(_chain_joint(prefix, chain, i, parent))
        parent = link["name"]
    for frame in doc["frames"]:
        if frame["body"] == prefix and frame["name"] == "Clubhead":
            frame["body"] = parent
    doc["coordinate_order"] = list(doc["coordinate_order"]) + list(chain.coordinates())
    doc["club"]["shaft"] = {
        **chain.record,
        "coordinates": list(chain.coordinates()),
        "tip_link": parent,
        "club_body": prefix,
    }
    _attach_shaft_markers_to_link_zero(doc, f"{prefix}/Shaft Link 0")
    return doc


def _attach_shaft_markers_to_link_zero(doc: dict[str, Any], link0: str) -> None:
    """Move the shaft markers off the tip link onto ``link0`` (#15150 C23).

    The ``Clubhead`` frame (now on the tip link) carries the whole club
    cluster; only the head triad belongs to the head. The rest (the shaft
    markers) go to a ``SHAFT_MARKER_FRAME`` frame on ``link0`` with the same
    placement, so their offsets and rest positions are unchanged (every link
    frame is the club frame at zero deflection) and a bend past joint 0 no
    longer carries them with the head. No-op without shaft markers.
    """
    from src.shared.python.motion_matching.execution.club_markers import (
        CLUB_MARKER_BODY,
        HEAD_TRIAD,
        SHAFT_MARKER_FRAME,
    )

    shaft_markers = [
        attachment
        for label, attachment in doc.get("marker_attachments", {}).items()
        if attachment["body"] == CLUB_MARKER_BODY and label not in HEAD_TRIAD
    ]
    head = next((f for f in doc["frames"] if f["name"] == CLUB_MARKER_BODY), None)
    if not shaft_markers or head is None:
        return
    doc["frames"].append(
        {"name": SHAFT_MARKER_FRAME, "body": link0, "placement": head["placement"]}
    )
    for attachment in shaft_markers:
        attachment["body"] = SHAFT_MARKER_FRAME
    doc["club"]["shaft"]["shaft_marker_link"] = link0


def clamped_shaft_document(
    chain: ShaftChain, *, gravity: Sequence[float] = (0.0, 0.0, 0.0)
) -> dict[str, Any]:
    """Grip-clamped shaft plus head as a minimal spec (reference studies).

    The club body is welded to the world (a joint with no primitives) with
    only the root shaft piece; the links and joints are those of
    :func:`apply_shaft_chain`. Used by the static, modal and render checks.
    """
    prefix = f"clamped_{chain.club.name}{CLUB_BODY_SUFFIX}"
    head = next(
        s for s in club_solids(prefix, chain.club) if s["name"].endswith("Clubhead")
    )
    bodies = [
        {"name": "world", "solids": []},
        {
            "name": prefix,
            "solids": [_shaft_piece(prefix, chain, (0.0, chain.joint_s_m[0]), "Root")],
        },
    ]
    joints = [
        {
            "name": f"{prefix}/Clamp",
            "parent": "world",
            "child": prefix,
            "parent_to_base": np.eye(4).tolist(),
            "child_to_follower": np.eye(4).tolist(),
            "primitives": [],
        }
    ]
    parent = prefix
    for i, bounds in enumerate(chain.link_bounds_m):
        solids = [_shaft_piece(prefix, chain, bounds, f"Link {i}")]
        if i == chain.n_links - 1:
            solids.append(head)
        bodies.append({"name": f"{prefix}/Shaft Link {i}", "solids": solids})
        joints.append(_chain_joint(prefix, chain, i, parent))
        parent = f"{prefix}/Shaft Link {i}"
    return {
        "gravity_m_s2": list(gravity),
        "coordinate_order": list(chain.coordinates()),
        "bodies": bodies,
        "joints": joints,
        "tip_body": parent,
        "tip_point_m": [0.0, 0.0, HEAD_HEIGHT_M],
    }


# --- R11 receipt verifier (#12691) --------------------------------------------
#
# The committed receipt records per-engine differences, but a recorded
# verdict is not evidence: ``verify_chain_receipt`` recomputes pass/fail
# from the raw values, under both the evidence gate's absolute bound and a
# relative bound against the peak deflection, and refuses malformed input.
# The absolute bound is the pre-existing gate bound (1e-8 m); it is not
# loosened. Recorded coordinate errors reach 5.6e-6 rad (Drake/Pinocchio,
# whole impact window); the coordinate bound keeps an order of magnitude
# over that without approaching the forged-record scale.

#: Absolute deflection-difference bound, metres (pre-existing gate bound).
RECEIPT_DEFLECTION_ATOL_M = 1e-8
#: Deflection difference relative to the peak clubhead deflection.
RECEIPT_DEFLECTION_REL_TOL = 1e-7
#: Whole-window coordinate-error bound, radians (evidence gate only; the
#: replay parity tolerance stays in ``test_flex_shaft_parity.py``).
RECEIPT_COORDINATE_ATOL_RAD = 1e-4
RECEIPT_REFERENCE_ENGINE = "mujoco"


def _receipt_number(value: object, field: str) -> float:
    """One receipt field as a finite float (DbC: bool/NaN/inf/wrong-type out)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"r11_chain_receipt.{field} must be a number, got {type(value).__name__}"
        )
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"r11_chain_receipt.{field} overflows a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"r11_chain_receipt.{field} must be finite, got {number!r}")
    return number


def _receipt_nonnegative(value: object, field: str) -> float:
    number = _receipt_number(value, field)
    if number < 0.0:
        raise ValueError(f"r11_chain_receipt.{field} must be >= 0, got {number!r}")
    return number


def verify_chain_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the R11 (#12691) impact-window verdict from raw values.

    Preconditions (``ValueError`` otherwise): ``receipt`` is a mapping with
    an ``impact_window`` mapping whose ``engines`` cover exactly
    :data:`CHAIN_ENGINES`, a positive finite ``max_clubhead_deflection_m``
    scale, finite non-negative per-engine deflection differences and
    coordinate errors, a zero MuJoCo self-difference, and a ``refusal``
    string naming Simscape and no chain engine. Any recorded verdict or
    claimed pass in the receipt is ignored.

    Postcondition: ``pass`` is ``True`` only when every engine is within
    both deflection bounds (absolute and relative to the peak deflection)
    and the coordinate bound; each engine entry reports the recomputed
    relative difference and its own within-tolerance flag.
    """
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a mapping (r11_chain_receipt)")
    window = receipt.get("impact_window")
    if not isinstance(window, Mapping):
        raise ValueError("r11_chain_receipt.impact_window must be a mapping")
    engines = window.get("engines")
    if not isinstance(engines, Mapping):
        raise ValueError("r11_chain_receipt.impact_window.engines must be a mapping")
    if set(engines) != set(CHAIN_ENGINES):
        raise ValueError(
            "r11_chain_receipt engines must cover exactly CHAIN_ENGINES; "
            f"missing {sorted(set(CHAIN_ENGINES) - set(engines))}, "
            f"unexpected {sorted(set(engines) - set(CHAIN_ENGINES))}"
        )
    refusal = receipt.get("refusal")
    if not isinstance(refusal, str):
        raise ValueError("r11_chain_receipt.refusal must be a string")
    lowered = refusal.lower()
    if "simscape" not in lowered or any(name in lowered for name in CHAIN_ENGINES):
        raise ValueError(
            "r11_chain_receipt.refusal must name simscape and no chain engine"
        )
    scale = _receipt_number(
        window.get("max_clubhead_deflection_m"),
        "impact_window.max_clubhead_deflection_m",
    )
    if scale <= 0.0:
        raise ValueError(
            "r11_chain_receipt.impact_window.max_clubhead_deflection_m "
            f"must be > 0, got {scale!r}"
        )
    verdict_engines: dict[str, Any] = {}
    all_within = True
    for name in sorted(CHAIN_ENGINES):
        entry = engines[name]
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"r11_chain_receipt.impact_window.engines.{name} must be a mapping"
            )
        difference = _receipt_nonnegative(
            entry.get("max_deflection_difference_vs_mujoco_m"),
            f"impact_window.engines.{name}.max_deflection_difference_vs_mujoco_m",
        )
        coordinate = _receipt_nonnegative(
            entry.get("max_coordinate_error_vs_reference_rad"),
            f"impact_window.engines.{name}.max_coordinate_error_vs_reference_rad",
        )
        if name == RECEIPT_REFERENCE_ENGINE and difference != 0.0:
            raise ValueError(
                "r11_chain_receipt mujoco self-difference must be exactly 0.0"
            )
        relative = difference / scale
        within = (
            difference <= RECEIPT_DEFLECTION_ATOL_M
            and relative <= RECEIPT_DEFLECTION_REL_TOL
            and coordinate <= RECEIPT_COORDINATE_ATOL_RAD
        )
        all_within = all_within and within
        verdict_engines[name] = {
            "deflection_difference_m": difference,
            "relative_difference": relative,
            "coordinate_error_rad": coordinate,
            "within_tolerance": within,
        }
    return {
        "pass": all_within,
        "scale_m": scale,
        "reference_engine": RECEIPT_REFERENCE_ENGINE,
        "engines": verdict_engines,
    }
