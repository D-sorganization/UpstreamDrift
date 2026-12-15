"""#16346 WP-2: the OpenSim muscle ABI is resolved by capability, not by class.

The fakes below model the *binding surface*, not physics: a base ``Muscle``
with activation get/set and tendon force only, and a Millard-like subclass that
adds the tendon-compliance flag and the two stiffness accessors.  Both
stiffness accessors are state-aware, exactly as the native binding
(``getFiberStiffnessAlongTendon(state)``, ``getTendonStiffness(state)``); only
the compliance flag takes no state.  No OpenSim runtime is needed; the native
check is ``tests/opensim/test_muscle_abi_native.py`` (``requires_opensim``).
"""

from __future__ import annotations

import pytest

from src.engines.physics_engines.opensim.python.muscle_abi import (
    QUALIFIED_OPENSIM_VERSION,
    MuscleAbi,
    MuscleAbiMember,
    MuscleAbiUnavailable,
    OpenSimMuscleAbiReport,
    abi_qualified,
    muscle_activation,
    muscle_fiber_stiffness_along_tendon,
    muscle_ignores_tendon_compliance,
    muscle_tendon_force,
    muscle_tendon_stiffness,
    parse_opensim_version,
    probe_muscle,
    probe_opensim_muscle_abi,
    set_muscle_activation,
)

pytestmark = pytest.mark.unit

STATE = object()


class _BaseMuscle:
    """The Muscle base ABI: activation get/set and tendon force only."""

    def __init__(self, name: str = "base") -> None:
        self._name = name
        self._activation = 0.0
        self._tendon_force = 12.5

    def getName(self) -> str:
        return self._name

    def getActivation(self, state: object) -> float:
        return self._activation

    def setActivation(self, state: object, value: float) -> None:
        self._activation = float(value)

    def getTendonForce(self, state: object) -> float:
        return self._tendon_force


class _MillardMuscle(_BaseMuscle):
    """A Millard-like subclass: compliance flag plus both stiffness members."""

    def __init__(self, name: str = "millard") -> None:
        super().__init__(name)
        self.stiffness_states: list[object] = []

    def get_ignore_tendon_compliance(self) -> bool:
        return True

    def getFiberStiffnessAlongTendon(self, state: object) -> float:
        return 3.0

    def getTendonStiffness(self, state: object) -> float:
        self.stiffness_states.append(state)
        return 4.0


class _MuscleSet:
    def __init__(self, muscles: list[object]) -> None:
        self._muscles = muscles

    def getSize(self) -> int:
        return len(self._muscles)

    def get(self, index: int) -> object:
        return self._muscles[index]


class _Model:
    def __init__(self, muscles: list[object]) -> None:
        self._set = _MuscleSet(muscles)

    def getMuscles(self) -> _MuscleSet:
        return self._set


class _Runtime:
    version = "4.6"

    @classmethod
    def GetVersion(cls) -> str:
        return cls.version


class _UnnamedMuscle:
    pass


# --- runtime version -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4.6", (4, 6, 0)),
        ("4.6.0", (4, 6, 0)),
        ("4.5.1", (4, 5, 1)),
        ("4.6-2026-06-22-85aaf64", (4, 6, 0)),
    ],
)
def test_parse_opensim_version_variants(text: str, expected: tuple[int, ...]) -> None:
    assert parse_opensim_version(text) == expected


@pytest.mark.parametrize("text", ["", "opensim", "4", "4.6.0.1", "v4.6"])
def test_parse_opensim_version_rejects_non_versions(text: str) -> None:
    with pytest.raises(ValueError, match="not an OpenSim version"):
        parse_opensim_version(text)


def test_parse_opensim_version_rejects_non_string() -> None:
    with pytest.raises(TypeError, match="version text must be a string"):
        parse_opensim_version(None)  # type: ignore[arg-type]


def test_abi_qualified_threshold() -> None:
    assert QUALIFIED_OPENSIM_VERSION == (4, 6, 0)
    assert not abi_qualified((4, 5, 9))
    assert abi_qualified((4, 6, 0))
    assert abi_qualified((5, 0, 0))


@pytest.mark.parametrize("version", [(4, 6), (4, -1, 0), ("4", 6, 0)])
def test_abi_qualified_rejects_malformed_version(version: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        abi_qualified(version)  # type: ignore[arg-type]


# --- per-muscle probe ------------------------------------------------------


def test_probe_base_muscle_reports_missing_optional_members() -> None:
    abi = probe_muscle(_BaseMuscle())
    assert abi.muscle_name == "base"
    assert abi.muscle_type == "_BaseMuscle"
    assert abi.complete
    assert abi.missing_required == frozenset()
    assert abi.supports(MuscleAbiMember.TENDON_FORCE)
    assert not abi.supports(MuscleAbiMember.IGNORE_TENDON_COMPLIANCE)
    assert MuscleAbiMember.IGNORE_TENDON_COMPLIANCE in abi.optional_missing


def test_probe_millard_like_muscle_supports_every_member() -> None:
    abi = probe_muscle(_MillardMuscle())
    assert abi.complete
    assert abi.optional_missing == frozenset()
    assert abi.supports(MuscleAbiMember.TENDON_STIFFNESS)


def test_probe_requires_a_named_muscle() -> None:
    with pytest.raises(TypeError, match="getName"):
        probe_muscle(_UnnamedMuscle())


def test_require_member_fails_closed_with_a_named_reason() -> None:
    abi = probe_muscle(_BaseMuscle("soleus"))
    with pytest.raises(MuscleAbiUnavailable, match="soleus.*get_ignore_tendon"):
        abi.require(MuscleAbiMember.IGNORE_TENDON_COMPLIANCE)


def test_muscle_abi_dataclass_validates_its_fields() -> None:
    with pytest.raises(ValueError, match="muscle_name"):
        MuscleAbi(
            muscle_name="",
            muscle_type="Muscle",
            available=frozenset(),
        )
    with pytest.raises(TypeError, match="available"):
        MuscleAbi(
            muscle_name="m",
            muscle_type="Muscle",
            available=frozenset({"not-a-member"}),
        )


# --- accessors ------------------------------------------------------------


def test_activation_and_tendon_force_delegate_to_the_engine() -> None:
    muscle = _BaseMuscle()
    set_muscle_activation(muscle, STATE, 0.25)
    assert muscle_activation(muscle, STATE) == pytest.approx(0.25)
    assert muscle_tendon_force(muscle, STATE) == pytest.approx(12.5)


@pytest.mark.parametrize("activation", [0.0, 1.0])
def test_set_activation_accepts_the_closed_bounds(activation: float) -> None:
    muscle = _BaseMuscle()
    set_muscle_activation(muscle, STATE, activation)
    assert muscle_activation(muscle, STATE) == activation


@pytest.mark.parametrize("activation", [-0.01, 1.01, float("nan"), float("inf")])
def test_set_activation_rejects_out_of_contract_values_before_the_engine(
    activation: float,
) -> None:
    muscle = _BaseMuscle()
    with pytest.raises(ValueError, match="activation"):
        set_muscle_activation(muscle, STATE, activation)
    assert muscle_activation(muscle, STATE) == 0.0


@pytest.mark.parametrize("activation", [True, "0.5", None])
def test_set_activation_rejects_non_numeric_types(activation: object) -> None:
    muscle = _BaseMuscle()
    with pytest.raises(TypeError, match="activation"):
        set_muscle_activation(muscle, STATE, activation)  # type: ignore[arg-type]


def test_accessors_reject_a_missing_state() -> None:
    muscle = _BaseMuscle()
    with pytest.raises(TypeError, match="state"):
        muscle_tendon_force(muscle, None)
    with pytest.raises(TypeError, match="state"):
        muscle_activation(muscle, None)


def test_optional_accessors_return_none_when_the_member_is_absent() -> None:
    muscle = _BaseMuscle()
    assert muscle_ignores_tendon_compliance(muscle) is None
    assert muscle_fiber_stiffness_along_tendon(muscle, STATE) is None
    assert muscle_tendon_stiffness(muscle, STATE) is None


def test_optional_accessors_return_the_engine_values_when_present() -> None:
    muscle = _MillardMuscle()
    assert muscle_ignores_tendon_compliance(muscle) is True
    assert muscle_fiber_stiffness_along_tendon(muscle, STATE) == pytest.approx(3.0)
    assert muscle_tendon_stiffness(muscle, STATE) == pytest.approx(4.0)


def test_tendon_stiffness_forwards_the_state_to_the_engine() -> None:
    """``getTendonStiffness`` is state-aware in OpenSim 4.6 (review B1)."""
    muscle = _MillardMuscle()
    muscle_tendon_stiffness(muscle, STATE)
    assert muscle.stiffness_states == [STATE]


def test_tendon_stiffness_rejects_a_missing_state() -> None:
    muscle = _MillardMuscle()
    with pytest.raises(TypeError, match="state"):
        muscle_tendon_stiffness(muscle, None)
    assert muscle.stiffness_states == []


def test_required_accessor_fails_closed_on_a_muscle_without_it() -> None:
    class _ActivationOnly:
        def getName(self) -> str:
            return "truncated"

        def getActivation(self, state: object) -> float:
            return 0.0

        def setActivation(self, state: object, value: float) -> None:
            return None

    with pytest.raises(MuscleAbiUnavailable, match="truncated.*getTendonForce"):
        muscle_tendon_force(_ActivationOnly(), STATE)


# --- runtime + model report ------------------------------------------------


def test_probe_opensim_muscle_abi_reports_runtime_and_model() -> None:
    report = probe_opensim_muscle_abi(
        _Runtime(), _Model([_BaseMuscle("a"), _MillardMuscle("b")])
    )
    assert report.version_text == "4.6"
    assert report.version == (4, 6, 0)
    assert report.qualified
    assert report.complete
    assert [m.muscle_name for m in report.muscles] == ["a", "b"]
    assert report.unsupported_optional == frozenset(
        {
            MuscleAbiMember.IGNORE_TENDON_COMPLIANCE,
            MuscleAbiMember.FIBER_STIFFNESS_ALONG_TENDON,
            MuscleAbiMember.TENDON_STIFFNESS,
        }
    )


def test_report_is_not_qualified_below_4_6() -> None:
    class _OldRuntime(_Runtime):
        version = "4.5.1"

    report = probe_opensim_muscle_abi(_OldRuntime(), _Model([_BaseMuscle()]))
    assert not report.qualified
    with pytest.raises(MuscleAbiUnavailable, match="4.5.1.*4.6"):
        report.require_qualified()


def test_probe_opensim_muscle_abi_requires_a_runtime_and_a_model() -> None:
    with pytest.raises(TypeError, match="GetVersion"):
        probe_opensim_muscle_abi(object(), _Model([]))
    with pytest.raises(TypeError, match="getMuscles"):
        probe_opensim_muscle_abi(_Runtime(), object())


def test_report_dataclass_validates_the_version() -> None:
    with pytest.raises(ValueError, match="version"):
        OpenSimMuscleAbiReport(version_text="4.6", version=(4, 6), muscles=())
