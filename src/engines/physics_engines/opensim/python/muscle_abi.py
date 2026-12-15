"""OpenSim muscle ABI, resolved by capability instead of by concrete class.

OpenSim's muscle hierarchy does not guarantee one method set per muscle object.
Activation get/set and tendon force are the surface every muscle object must
carry.  The tendon-compliance flag and the stiffness accessors
(``getFiberStiffnessAlongTendon(state)`` and ``getTendonStiffness(state)``,
both declared on the OpenSim 4.6 ``Muscle`` base) are treated as optional: a
muscle-like object handed back by the bindings is not guaranteed to expose
them, and calling an absent member raises ``AttributeError`` in the middle of
a simulation, naming neither the model nor the member that was missing.

This module is the one place that declares the members this codebase calls
(:class:`MuscleAbiMember`), probes them per muscle object
(:func:`probe_muscle`), and fails closed with a named reason
(:class:`MuscleAbiUnavailable`) instead of an anonymous attribute error.  The
runtime release is part of the ABI: the epic requires OpenSim 4.6, so
:func:`parse_opensim_version` and :func:`abi_qualified` qualify the loaded SDK
and :class:`OpenSimMuscleAbiReport` keeps the version text next to the member
table.

Scope note: epic #16346 publishes no per-work-package acceptance criteria (its
body is a one-line owner-approved summary), so this module implements the
literal WP-2 title -- the OpenSim 4.6 muscle ABI -- as the binding-member
contract above.

Non-claims: a resolved member proves that the binding exists, not that the
number it returns is physiologically valid.  This module performs no physics
and loads no OpenSim runtime itself; callers pass the muscle objects in.

Design by Contract:
    - Required members (activation get/set, tendon force) must exist; a
      missing one raises :class:`MuscleAbiUnavailable` naming muscle and member.
    - Optional members return ``None`` when absent, never a guessed value.
    - A state argument is never ``None`` (``TypeError``), and an activation is
      a finite real in ``[0, 1]`` (``TypeError`` for the wrong type,
      ``ValueError`` otherwise) checked before the engine is touched.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import math
import re
from typing import Any

from src.shared.python.engine_core.capabilities import CapabilityUnavailable

__all__ = [
    "QUALIFIED_OPENSIM_VERSION",
    "REQUIRED_MEMBERS",
    "MuscleAbi",
    "MuscleAbiMember",
    "MuscleAbiUnavailable",
    "OPTIONAL_MEMBERS",
    "OpenSimMuscleAbiReport",
    "abi_qualified",
    "muscle_activation",
    "muscle_fiber_stiffness_along_tendon",
    "muscle_ignores_tendon_compliance",
    "muscle_tendon_force",
    "muscle_tendon_stiffness",
    "parse_opensim_version",
    "probe_muscle",
    "probe_opensim_muscle_abi",
    "set_muscle_activation",
]

QUALIFIED_OPENSIM_VERSION = (4, 6, 0)
"""The muscle ABI is qualified on OpenSim 4.6 (epic #16346)."""

_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?(?:$|[-+ ])")


class MuscleAbiMember(str, Enum):
    """One member of the muscle binding surface; the value is the binding name.

    The arity is part of the ABI: activation, tendon force and both stiffness
    accessors take a ``SimTK::State`` (``getTendonStiffness(state)`` included,
    as in OpenSim 4.6); only the tendon-compliance flag takes no argument.
    """

    ACTIVATION = "getActivation"
    SET_ACTIVATION = "setActivation"
    TENDON_FORCE = "getTendonForce"
    IGNORE_TENDON_COMPLIANCE = "get_ignore_tendon_compliance"
    FIBER_STIFFNESS_ALONG_TENDON = "getFiberStiffnessAlongTendon"
    TENDON_STIFFNESS = "getTendonStiffness"


REQUIRED_MEMBERS: frozenset[MuscleAbiMember] = frozenset(
    {
        MuscleAbiMember.ACTIVATION,
        MuscleAbiMember.SET_ACTIVATION,
        MuscleAbiMember.TENDON_FORCE,
    }
)
"""Members every supported OpenSim muscle must expose."""

OPTIONAL_MEMBERS: frozenset[MuscleAbiMember] = frozenset(MuscleAbiMember) - (
    REQUIRED_MEMBERS
)
"""Members not guaranteed on every muscle; absence is reported, not raised."""


class MuscleAbiUnavailable(CapabilityUnavailable):
    """A required muscle ABI member is absent from the object that was probed."""


@dataclass(frozen=True)
class MuscleAbi:
    """The ABI of one muscle object: its name, class and available members."""

    muscle_name: str
    muscle_type: str
    available: frozenset[MuscleAbiMember]

    def __post_init__(self) -> None:
        if not isinstance(self.muscle_name, str) or not self.muscle_name.strip():
            raise ValueError("muscle_name must be a non-empty string")
        if not isinstance(self.muscle_type, str) or not self.muscle_type.strip():
            raise ValueError("muscle_type must be a non-empty string")
        if not isinstance(self.available, frozenset) or not all(
            isinstance(member, MuscleAbiMember) for member in self.available
        ):
            raise TypeError("available must be a frozenset of MuscleAbiMember")

    @property
    def missing_required(self) -> frozenset[MuscleAbiMember]:
        """Required members this object does not expose."""
        return REQUIRED_MEMBERS - self.available

    @property
    def optional_missing(self) -> frozenset[MuscleAbiMember]:
        """Optional members this object does not expose."""
        return OPTIONAL_MEMBERS - self.available

    @property
    def complete(self) -> bool:
        """Whether every required member is available."""
        return not self.missing_required

    def supports(self, member: MuscleAbiMember) -> bool:
        """Whether this muscle exposes ``member``."""
        if not isinstance(member, MuscleAbiMember):
            raise TypeError(f"member must be a MuscleAbiMember, got {member!r}")
        return member in self.available

    def require(self, member: MuscleAbiMember) -> None:
        """Raise :class:`MuscleAbiUnavailable` unless ``member`` is available."""
        if not self.supports(member):
            raise _unavailable(self, member)


def _unavailable(abi: MuscleAbi, member: MuscleAbiMember) -> MuscleAbiUnavailable:
    return MuscleAbiUnavailable(
        f"OpenSim muscle {abi.muscle_name!r} ({abi.muscle_type}) does not expose "
        f"the ABI member {member.value!r}"
    )


def _muscle_abi(muscle: Any) -> MuscleAbi:
    """Probe without validating ``muscle``; used by the accessors."""
    get_name = getattr(muscle, "getName", None)
    name = str(get_name()) if callable(get_name) else type(muscle).__name__
    available = frozenset(
        member
        for member in MuscleAbiMember
        if callable(getattr(muscle, member.value, None))
    )
    return MuscleAbi(name, type(muscle).__name__, available)


def probe_muscle(muscle: Any) -> MuscleAbi:
    """Return the ABI of ``muscle`` (see :class:`MuscleAbi`).

    Preconditions (``TypeError``): ``muscle`` is not ``None`` and exposes a
    callable ``getName()``.  Postcondition: ``available`` is exactly the set of
    :class:`MuscleAbiMember` bindings found on the object; nothing is assumed
    from its class name.
    """
    if muscle is None:
        raise TypeError("muscle must be an OpenSim muscle object, not None")
    if not callable(getattr(muscle, "getName", None)):
        raise TypeError(
            f"muscle must expose getName(); got {type(muscle).__name__} without it"
        )
    return _muscle_abi(muscle)


def _bound(muscle: Any, member: MuscleAbiMember) -> Callable[..., Any]:
    """Return the bound member or raise the named capability error."""
    method = getattr(muscle, member.value, None)
    if not callable(method):
        raise _unavailable(_muscle_abi(muscle), member)
    return method


def _optional(muscle: Any, member: MuscleAbiMember) -> Callable[..., Any] | None:
    method = getattr(muscle, member.value, None)
    return method if callable(method) else None


def _require_state(state: Any) -> None:
    if state is None:
        raise TypeError("state must be an OpenSim State, not None")


def _require_activation(activation: Any) -> float:
    """Return ``activation`` as a float after the ABI domain check."""
    if isinstance(activation, bool) or not isinstance(activation, (int, float)):
        raise TypeError(
            f"activation must be a real number, got {type(activation).__name__}"
        )
    value = float(activation)
    if not math.isfinite(value):
        raise ValueError(f"activation must be finite, got {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"activation must be within [0, 1], got {value!r}")
    return value


def muscle_activation(muscle: Any, state: Any) -> float:
    """The muscle activation at ``state`` (``getActivation``)."""
    _require_state(state)
    return float(_bound(muscle, MuscleAbiMember.ACTIVATION)(state))


def set_muscle_activation(muscle: Any, state: Any, activation: float) -> None:
    """Set the muscle activation at ``state`` after validating the domain.

    Postcondition: the engine received a finite value in ``[0, 1]``; it may
    still clamp it to its own activation bounds.  An invalid value raises
    before the engine is touched.
    """
    _require_state(state)
    value = _require_activation(activation)
    _bound(muscle, MuscleAbiMember.SET_ACTIVATION)(state, value)


def muscle_tendon_force(muscle: Any, state: Any) -> float:
    """The tendon force at ``state`` (``getTendonForce``), unclamped."""
    _require_state(state)
    return float(_bound(muscle, MuscleAbiMember.TENDON_FORCE)(state))


def muscle_ignores_tendon_compliance(muscle: Any) -> bool | None:
    """The tendon-compliance flag, or ``None`` when the muscle has no such flag."""
    method = _optional(muscle, MuscleAbiMember.IGNORE_TENDON_COMPLIANCE)
    return None if method is None else bool(method())


def muscle_fiber_stiffness_along_tendon(muscle: Any, state: Any) -> float | None:
    """The fibre stiffness along the tendon at ``state``, or ``None`` if absent."""
    _require_state(state)
    method = _optional(muscle, MuscleAbiMember.FIBER_STIFFNESS_ALONG_TENDON)
    return None if method is None else float(method(state))


def muscle_tendon_stiffness(muscle: Any, state: Any) -> float | None:
    """The tendon stiffness at ``state``, or ``None`` if the member is absent.

    Precondition: ``state`` is not ``None`` (``TypeError``), checked before the
    engine is touched; ``getTendonStiffness`` is state-aware in OpenSim 4.6.
    """
    _require_state(state)
    method = _optional(muscle, MuscleAbiMember.TENDON_STIFFNESS)
    return None if method is None else float(method(state))


def parse_opensim_version(text: str) -> tuple[int, int, int]:
    """Parse ``opensim.GetVersion()`` text into ``(major, minor, patch)``.

    Accepts ``"4.6"``, ``"4.6.0"`` and the dated form
    ``"4.6-2026-06-22-85aaf64"``; the patch defaults to 0.

    Raises:
        TypeError: ``text`` is not a string.
        ValueError: ``text`` does not start with a ``major.minor[.patch]``
            version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version text must be a string, got {type(text).__name__}")
    match = _VERSION_PATTERN.match(text.strip())
    if match is None:
        raise ValueError(f"not an OpenSim version: {text!r}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def _require_version(version: Any) -> tuple[int, int, int]:
    if not isinstance(version, tuple) or len(version) != 3:
        raise ValueError(
            f"version must be a (major, minor, patch) tuple, got {version!r}"
        )
    for part in version:
        if isinstance(part, bool) or not isinstance(part, int):
            raise TypeError(f"version components must be ints, got {version!r}")
        if part < 0:
            raise ValueError(f"version components must be non-negative: {version!r}")
    return version


def abi_qualified(version: tuple[int, int, int]) -> bool:
    """Whether ``version`` is at or above the qualified OpenSim 4.6 release."""
    return _require_version(version) >= QUALIFIED_OPENSIM_VERSION


@dataclass(frozen=True)
class OpenSimMuscleAbiReport:
    """The loaded OpenSim release and the ABI of every muscle in one model."""

    version_text: str
    version: tuple[int, int, int]
    muscles: tuple[MuscleAbi, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.version_text, str) or not self.version_text.strip():
            raise ValueError("version_text must be a non-empty string")
        _require_version(self.version)
        if not isinstance(self.muscles, tuple) or not all(
            isinstance(muscle, MuscleAbi) for muscle in self.muscles
        ):
            raise TypeError("muscles must be a tuple of MuscleAbi")

    @property
    def qualified(self) -> bool:
        """Whether the runtime release is the qualified one."""
        return abi_qualified(self.version)

    @property
    def complete(self) -> bool:
        """Whether every muscle exposes every required member."""
        return all(muscle.complete for muscle in self.muscles)

    @property
    def unsupported_optional(self) -> frozenset[MuscleAbiMember]:
        """Optional members that at least one muscle in the model lacks."""
        return frozenset(
            member for muscle in self.muscles for member in muscle.optional_missing
        )

    def require_qualified(self) -> None:
        """Raise :class:`MuscleAbiUnavailable` unless the runtime is qualified."""
        if not self.qualified:
            raise MuscleAbiUnavailable(
                f"OpenSim {self.version_text} is not the qualified muscle ABI "
                f"release {'{}.{}.{}'.format(*QUALIFIED_OPENSIM_VERSION)}"
            )


def probe_opensim_muscle_abi(osim: Any, model: Any) -> OpenSimMuscleAbiReport:
    """Probe the runtime release and every muscle of ``model``.

    Preconditions (``TypeError``): ``osim`` exposes ``GetVersion()`` and
    ``model`` exposes ``getMuscles()``.  Postcondition: the report carries the
    parsed version and one :class:`MuscleAbi` per muscle, in model order.  A
    muscle with missing optional members is reported, never fatal.
    """
    get_version = getattr(osim, "GetVersion", None)
    if not callable(get_version):
        raise TypeError(
            f"osim must expose GetVersion(); got {type(osim).__name__} without it"
        )
    get_muscles = getattr(model, "getMuscles", None)
    if not callable(get_muscles):
        raise TypeError(
            f"model must expose getMuscles(); got {type(model).__name__} without it"
        )
    version_text = str(get_version())
    muscle_set = get_muscles()
    muscles = tuple(
        probe_muscle(muscle_set.get(index)) for index in range(muscle_set.getSize())
    )
    return OpenSimMuscleAbiReport(
        version_text=version_text,
        version=parse_opensim_version(version_text),
        muscles=muscles,
    )
