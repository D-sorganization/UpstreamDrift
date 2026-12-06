"""Registry API for grip hand visual backends (ADR-0057 A3)."""

from __future__ import annotations

import pytest

from src.shared.python.grip_spec import GripSpec
from src.shared.python.model_appearance.hand_backends import (
    HandVisualBackend,
    HandVisualResult,
    build_hand_visual,
    get_hand_visual_backend,
    list_hand_visual_backends,
    register_hand_visual_backend,
)
from src.shared.python.model_appearance.hand_backends import registry

pytestmark = pytest.mark.unit

#: Captured at import, before the autouse fixture empties the registry.
_REAL_BUILTIN_MODULES: tuple[str, ...] = registry._BUILTIN_BACKEND_MODULES

#: Backends whose builders need no vendored asset, so their absence is always
#: a registration regression rather than an environment difference.
ALWAYS_BUILDABLE_BACKENDS: frozenset[str] = frozenset(
    {"procedural_skin", "shadow", "skinned_human"}
)


@pytest.fixture(autouse=True)
def _empty_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(registry, "_BUILTIN_BACKEND_MODULES", ())
    monkeypatch.setattr(registry, "_LOADED_BUILTIN_MODULES", set())


def _record(name: str, *, default_enabled: bool = True) -> HandVisualBackend:
    def builder(grip_spec, side, joint_angles=None, *, grip_radius_m, skin_rgb=None):
        return (name, side, grip_radius_m, skin_rgb)

    return HandVisualBackend(
        name=name, builder=builder, description=name, default_enabled=default_enabled
    )


def test_register_get_and_list() -> None:
    register_hand_visual_backend(_record("beta"))
    register_hand_visual_backend(_record("alpha"))
    assert list_hand_visual_backends() == ("alpha", "beta")
    assert get_hand_visual_backend("alpha").name == "alpha"


def test_duplicate_name_is_rejected() -> None:
    register_hand_visual_backend(_record("alpha"))
    with pytest.raises(ValueError, match="already registered"):
        register_hand_visual_backend(_record("alpha"))


@pytest.mark.parametrize(
    "name", ["", "Alpha", "alpha-hand", "1hand", "alpha hand", "_x"]
)
def test_bad_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        register_hand_visual_backend(_record(name))


def test_unknown_name_raises_key_error_listing_known_names() -> None:
    register_hand_visual_backend(_record("alpha"))
    with pytest.raises(KeyError, match="alpha"):
        get_hand_visual_backend("nope")


def test_disabled_backend_is_hidden_by_default_but_builds_by_name() -> None:
    register_hand_visual_backend(_record("alpha"))
    register_hand_visual_backend(_record("lab", default_enabled=False))
    assert list_hand_visual_backends() == ("alpha",)
    assert list_hand_visual_backends(include_disabled=True) == ("alpha", "lab")
    out = build_hand_visual(
        GripSpec.legacy(),
        "lead",
        grip_radius_m=0.012,
        backend="lab",
        skin_rgb=(1.0, 0.0, 0.0),
    )
    assert out == ("lab", "lead", 0.012, (1.0, 0.0, 0.0))


def test_myohand_must_be_disabled_by_default() -> None:
    with pytest.raises(ValueError, match="myohand"):
        register_hand_visual_backend(_record("myohand"))
    register_hand_visual_backend(_record("myohand", default_enabled=False))
    assert list_hand_visual_backends() == ()
    assert list_hand_visual_backends(include_disabled=True) == ("myohand",)


def test_builtin_modules_register_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    module = types.ModuleType("_fake_hand_backend_module")
    calls: list[str] = []

    def register() -> None:
        calls.append("register")
        register_hand_visual_backend(_record("fake"))

    module.register = register  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(registry, "_BUILTIN_BACKEND_MODULES", (module.__name__,))
    assert calls == []
    assert list_hand_visual_backends() == ("fake",)
    assert list_hand_visual_backends() == ("fake",)
    assert calls == ["register"]


def test_a_failing_builtin_is_not_cached_as_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One built-in module failing must not freeze the registry at a prefix.

    A checkout can transiently fail a built-in (a missing vendored asset, an
    optional dependency). The reader must retry it on the next call rather than
    serve the shrunken set forever as if it were the complete one.
    """
    import sys
    import types

    class _Unavailable(RuntimeError):
        pass

    state = {"failed": True}

    def flaky_register() -> None:
        if state["failed"]:
            raise _Unavailable("vendored assets not initialised")

    def late_register() -> None:
        register_hand_visual_backend(_record("late"))

    first = types.ModuleType("_flaky_hand_backend_module")
    first.register = flaky_register  # type: ignore[attr-defined]
    second = types.ModuleType("_late_hand_backend_module")
    second.register = late_register  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, first.__name__, first)
    monkeypatch.setitem(sys.modules, second.__name__, second)
    monkeypatch.setattr(
        registry, "_BUILTIN_BACKEND_MODULES", (first.__name__, second.__name__)
    )

    with pytest.raises(_Unavailable):
        list_hand_visual_backends()

    state["failed"] = False
    assert list_hand_visual_backends() == ("late",)


def test_a_failed_builtin_is_retried_and_not_duplicate_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying the load must not re-register a built-in that already landed."""
    import sys
    import types

    class _Unavailable(RuntimeError):
        pass

    calls = {"early": 0, "late": 0}
    state = {"failed": True}

    def early_register() -> None:
        calls["early"] += 1
        register_hand_visual_backend(_record("early"))

    def late_register() -> None:
        calls["late"] += 1
        if state["failed"]:
            raise _Unavailable("vendored assets not initialised")

    first = types.ModuleType("_early_hand_backend_module")
    first.register = early_register  # type: ignore[attr-defined]
    second = types.ModuleType("_retry_hand_backend_module")
    second.register = late_register  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, first.__name__, first)
    monkeypatch.setitem(sys.modules, second.__name__, second)
    monkeypatch.setattr(
        registry, "_BUILTIN_BACKEND_MODULES", (first.__name__, second.__name__)
    )

    with pytest.raises(_Unavailable):
        list_hand_visual_backends()

    state["failed"] = False
    assert list_hand_visual_backends() == ("early",)
    assert calls == {"early": 1, "late": 2}


def test_registry_lists_every_builtin_that_can_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend a built-in module could build must never be silently absent.

    ``myohand`` legitimately registers nothing where the MoBL assets are
    missing, so the name list alone cannot tell an absent asset gate from a
    registration regression. Asserting each module's outcome here is what stops
    a conformance suite from quietly collecting a smaller backend set.
    """
    from src.shared.python.model_appearance.hand_backends.myohand import (
        myohand_assets_ready,
    )

    monkeypatch.setattr(registry, "_BUILTIN_BACKEND_MODULES", _REAL_BUILTIN_MODULES)

    listed = set(list_hand_visual_backends(include_disabled=True))
    assert listed >= ALWAYS_BUILDABLE_BACKENDS, (
        f"built-in backends missing: {sorted(ALWAYS_BUILDABLE_BACKENDS - listed)}"
    )
    if myohand_assets_ready():
        assert "myohand" in listed


def test_backend_record_validates_its_fields() -> None:
    with pytest.raises(TypeError):
        HandVisualBackend(name="alpha", builder="not callable", description="")  # type: ignore[arg-type]
    record = _record("alpha")
    assert record.capabilities == frozenset()
    assert record.default_enabled is True


def test_result_rejects_out_of_range_skin_colour() -> None:
    import numpy as np

    from src.shared.python.model_appearance.geometry import Mesh

    mesh = Mesh(np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int64))
    with pytest.raises(ValueError, match="skin_rgb"):
        HandVisualResult(
            backend="alpha",
            side="lead",
            mesh=mesh,
            skin_rgb=(1.2, 0.0, 0.0),
            grip_radius_m=0.012,
        )
