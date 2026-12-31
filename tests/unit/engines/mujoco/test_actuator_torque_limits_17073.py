"""#17073 (UD-C-03): golf-swing actuators must not exceed physiological torque.

A MuJoCo ``motor`` applies ``gear * ctrl``, so the reachable joint torque is
``|gear| * max|ctrlrange|``. The shipped models paired a gear of 15-150 with a
``ctrlrange`` that was already written in newton-metres, multiplying every
documented limit by up to 150 (spine sagittal: 150 * 130 = 19 500 N.m, against
the ~200-300 N.m an adult knee extensor can produce).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import mujoco  # noqa: E402

from mujoco_humanoid_golf.models import (  # noqa: E402
    FULL_BODY_GOLF_SWING_XML as HUMANOID_FULL_BODY_XML,
    UPPER_BODY_GOLF_SWING_XML as HUMANOID_UPPER_BODY_XML,
)
from mujoco_humanoid_golf.models_advanced import (  # noqa: E402
    ADVANCED_BIOMECHANICAL_GOLF_SWING_XML as HUMANOID_ADVANCED_XML,
)
from mujoco_humanoid_golf.models_pendulum import (  # noqa: E402
    TWO_LINK_INCLINED_PLANE_UNIVERSAL_XML as HUMANOID_TWO_LINK_XML,
)
from src.engines.physics_engines.mujoco.golf_swing_models_xml import (  # noqa: E402
    ADVANCED_BIOMECHANICAL_GOLF_SWING_XML,
    FULL_BODY_GOLF_SWING_XML,
    UPPER_BODY_GOLF_SWING_XML,
)
from src.engines.physics_engines.mujoco.head_models import (  # noqa: E402
    TWO_LINK_INCLINED_PLANE_UNIVERSAL_XML,
)

pytestmark = [pytest.mark.unit]

#: Upper end of adult maximal voluntary single-joint torque, with headroom for
#: the knee extensors (~200-300 N.m in dynamometry studies).
PHYSIOLOGICAL_CEILING_N_M = 500.0

MODEL_SOURCES = {
    "package-upper-body": UPPER_BODY_GOLF_SWING_XML,
    "package-full-body": FULL_BODY_GOLF_SWING_XML,
    "package-advanced": ADVANCED_BIOMECHANICAL_GOLF_SWING_XML,
    "humanoid-upper-body": HUMANOID_UPPER_BODY_XML,
    "humanoid-full-body": HUMANOID_FULL_BODY_XML,
    "humanoid-advanced": HUMANOID_ADVANCED_XML,
    "package-two-link": TWO_LINK_INCLINED_PLANE_UNIVERSAL_XML,
    "humanoid-two-link": HUMANOID_TWO_LINK_XML,
}

REPO_ROOT = Path(__file__).resolve().parents[4]
DOCS_PATH = (
    REPO_ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "mujoco"
    / "docs"
    / "GOLF_SWING_MODELS.md"
)

_DOC_ENTRY = re.compile(r"^\d+\.\s+(?P<label>.+?)\s+\((?P<limit>\d+)\s+Nm max\)$")


def _compile(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)


def _actuator_name(model: mujoco.MjModel, index: int) -> str:
    return model.actuator(index).name.removesuffix("_motor")


def _limit_n_m(model: mujoco.MjModel, index: int) -> float:
    gear = float(np.abs(model.actuator_gear[index]).max())
    return gear * float(np.abs(model.actuator_ctrlrange[index]).max())


@pytest.fixture(scope="module", params=MODEL_SOURCES, ids=MODEL_SOURCES.keys())
def model(request: pytest.FixtureRequest) -> mujoco.MjModel:
    """Compile one shipped golf-swing model per parameter."""
    return _compile(MODEL_SOURCES[request.param])


def test_actuator_torque_limits_are_physiological(model: mujoco.MjModel) -> None:
    """Every reachable joint torque stays under the physiological ceiling."""
    limits = {_actuator_name(model, i): _limit_n_m(model, i) for i in range(model.nu)}
    offenders = {
        name: limit
        for name, limit in limits.items()
        if limit > PHYSIOLOGICAL_CEILING_N_M
    }
    assert not offenders, (
        f"actuator limits above {PHYSIOLOGICAL_CEILING_N_M:g} N.m: {offenders}"
    )


def _documented_limits() -> dict[str, dict[str, float]]:
    text = DOCS_PATH.read_text(encoding="utf-8")
    sections = {
        "upper body": text.split("### 3. Upper Body Golf Swing", 1)[1].split(
            "### 4. Full Body Golf Swing", 1
        )[0],
        "full body": text.split("### 4. Full Body Golf Swing", 1)[1].split(
            "\n---\n", 1
        )[0],
    }
    parsed: dict[str, dict[str, float]] = {}
    for model_name, section in sections.items():
        entries: dict[str, float] = {}
        for line in section.splitlines():
            match = _DOC_ENTRY.match(line.strip())
            if match:
                label = match.group("label").strip().lower().removesuffix(" motor")
                entries[label] = float(match.group("limit"))
        parsed[model_name] = entries
    return parsed


@pytest.mark.parametrize(
    ("model_name", "xml"),
    [
        ("upper body", UPPER_BODY_GOLF_SWING_XML),
        ("full body", FULL_BODY_GOLF_SWING_XML),
    ],
)
def test_documented_limits_match_the_compiled_models(model_name: str, xml: str) -> None:
    """The N.m limits published in GOLF_SWING_MODELS.md equal the compiled ones."""
    documented = _documented_limits()
    assert documented[model_name], f"no '(N Nm max)' entries parsed for {model_name}"
    # The full-body page lists the shared arm and club motors by reference
    # ("Same arm/club motors as upper body model"), so fall back to that list.
    inherited = documented["upper body"] if model_name == "full body" else {}

    model = _compile(xml)
    for i in range(model.nu):
        name = _actuator_name(model, i).replace("_", " ")
        expected = documented[model_name].get(name, inherited.get(name))
        assert expected is not None, f"{name!r} is missing from the {model_name} docs"
        assert _limit_n_m(model, i) == pytest.approx(expected, abs=1e-9), (
            f"{name}: compiled {_limit_n_m(model, i):g} N.m != documented {expected:g} N.m"
        )


@pytest.mark.parametrize(
    "xml",
    [TWO_LINK_INCLINED_PLANE_UNIVERSAL_XML, HUMANOID_TWO_LINK_XML],
    ids=["package", "humanoid"],
)
def test_two_link_pendulum_effective_maximum_torque(xml: str) -> None:
    """#17120: saturated controls deliver the ctrlrange torque, not gear times it."""
    model = _compile(xml)
    data = mujoco.MjData(model)
    data.ctrl[:] = 1e6  # MuJoCo clamps to ctrlrange before applying the gear.
    mujoco.mj_forward(model, data)

    delivered = {
        _actuator_name(model, i): float(
            data.qfrc_actuator[model.jnt_dofadr[model.actuator_trnid[i, 0]]]
        )
        for i in range(model.nu)
    }
    assert delivered == pytest.approx(
        {"shoulder": 80.0, "wrist_u1": 30.0, "wrist_u2": 30.0}
    )
