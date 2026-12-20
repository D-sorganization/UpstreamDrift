"""Failing-first TDD & DbC tests for UpstreamDrift #15648 (Pillar 3).

The skinned hands and body are the default golfer model everywhere.
Left-handed golfers were the documented capsule/loft fallback in the
original spec until #15652; that mirror (#15682) has since landed, so a
left-handed spec is now the mirrored current model, never unmirrored
right-handed skinned hands and never the deprecated fallback.

Refs #15648
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
VERSIONS_PATH = REPO_ROOT / "src" / "config" / "golfer_model_versions.json"
REF_SPECS_PATH = REPO_ROOT / "src" / "config" / "golfer_reference_specs.json"


def _backends(document: dict) -> tuple[str, str, str]:
    subject = document.get("subject", {})
    revision = document.get("spec_revision", {})
    configuration = (
        revision.get("configuration") if isinstance(revision, dict) else None
    )
    return (
        str(subject.get("hand_visual_backend")),
        str(subject.get("body_visual_backend")),
        str(configuration),
    )


def test_golfer_model_versions_registry_pins_skinned_defaults() -> None:
    """DBC-15648-01: registry pins full_body_skinned_flex_v2 as current."""
    current = json.loads(VERSIONS_PATH.read_text(encoding="utf-8"))["current"]
    assert current["version"] == "full_body_skinned_flex_v2"
    assert current["hand_visual_backend"] == "skinned_human"
    assert current["body_visual_backend"] == "skinned_cc0"
    assert current["spec_revision_configuration"] == "skinned_hand_wrists"


def test_spec_params_default_is_right_handed() -> None:
    """DBC-15648-02a: the character-builder default handedness is right."""
    from src.shared.python.humanoid_character_builder.spec_params import (
        SpecCharacterParameters,
    )

    assert SpecCharacterParameters().handedness == "right"


def test_spec_params_rejects_unknown_handedness() -> None:
    """DBC-15648-01: unknown handedness fails closed."""
    from src.shared.python.humanoid_character_builder.spec_params import (
        SpecCharacterParameters,
    )

    with pytest.raises(ValueError, match="handedness"):
        SpecCharacterParameters(handedness="ambidextrous")  # type: ignore[call-arg]


def test_left_handed_params_recover_from_a_mirrored_document() -> None:
    """DBC-15648-02b as landed (#15652/#15682): params_from_spec reads the
    mirrored document's handedness instead of defaulting it away."""
    from src.shared.python.humanoid_character_builder.spec_params import (
        SpecCharacterParameters,
        params_from_spec,
    )

    document = {
        "subject": {
            "stature_m": 1.80,
            "mass_kg": 80.0,
            "trunk_scale": 1.0,
            "arm_scale": 1.0,
            "shoulder_scale": 1.0,
            "grip_roll_deg": 0.0,
            "handedness": "left",
            "hand_visual_backend": "skinned_human",
            "body_visual_backend": "skinned_cc0",
        },
        "club": {"name": "driver"},
        "spec_revision": {"configuration": "skinned_hand_wrists"},
    }
    params = params_from_spec(document)
    assert params == SpecCharacterParameters(
        stature_m=1.80, mass_kg=80.0, handedness="left"
    )
    assert _backends(document) == (
        "skinned_human",
        "skinned_cc0",
        "skinned_hand_wrists",
    )


def test_spec_params_handedness_roundtrips_through_dict() -> None:
    """DBC-15648-01/02: handedness is a validated parameter, default right."""
    from src.shared.python.humanoid_character_builder.spec_params import (
        SpecCharacterParameters,
    )

    assert (
        SpecCharacterParameters.from_dict({"handedness": "left"}).handedness == "left"
    )
    assert SpecCharacterParameters(handedness="left").to_dict()["handedness"] == "left"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        params = SpecCharacterParameters()
    assert params.handedness == "right"
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []


def test_draw_time_fallback_keeps_capsule_for_unrevised_specs_and_logs_deprecation() -> (
    None
):
    """DBC-15648-03: unrevised specs fall back to capsule/loft with one warning;
    revised specs resolve skinned with none. Unknown backends fail closed."""
    from src.shared.python.model_appearance import body_meshes, hand_spec

    assert hand_spec.DEFAULT_HAND_VISUAL_BACKEND == "capsule"

    probe = (
        "import logging, warnings\n"
        "from src.shared.python.model_appearance import hand_spec, body_meshes\n"
        "records = []\n"
        "class ListHandler(logging.Handler):\n"
        "    def emit(self, record): records.append(record.getMessage())\n"
        "logging.getLogger().addHandler(ListHandler())\n"
        "logging.getLogger().setLevel(logging.WARNING)\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always', DeprecationWarning)\n"
        "    unrevised = {'handedness': 'right'}\n"
        "    assert hand_spec.resolve_hand_visual_backend(unrevised) == 'capsule'\n"
        "    assert hand_spec.resolve_hand_visual_backend(unrevised) == 'capsule'\n"
        "    revised = {'handedness': 'right', 'spec_revision_configuration': 'skinned_hand_wrists'}\n"
        "    assert hand_spec.resolve_hand_visual_backend(revised) == 'skinned_human'\n"
        "    nested = {'subject': {'hand_visual_backend': 'skinned_human'}}\n"
        "    assert hand_spec.resolve_hand_visual_backend(nested) == 'skinned_human'\n"
        "    assert body_meshes.resolve_body_visual_backend(unrevised) == 'loft'\n"
        "    assert body_meshes.resolve_body_visual_backend(revised) == 'skinned_cc0'\n"
        "    try:\n"
        "        hand_spec.resolve_hand_visual_backend({'subject': {'hand_visual_backend': 'bogus'}})\n"
        "        raise AssertionError('unknown backend must fail closed')\n"
        "    except ValueError:\n"
        "        pass\n"
        "all_msgs = records + [str(w.message) for w in caught]\n"
        "warned = [m for m in all_msgs if 'capsule' in m.lower() and 'deprecat' in m.lower()]\n"
        "assert warned, f'Missing capsule deprecation warning: {all_msgs}'\n"
        "assert len(warned) == 1, f'Warning must be deduplicated once per process: {warned}'\n"
        "assert any('loft' in m.lower() and 'deprecat' in m.lower() for m in all_msgs), all_msgs\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env={
            **__import__("os").environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Draw-time fallback probe failed:\n{proc.stderr}"


def test_a_flat_explicit_current_backend_logs_no_deprecation(caplog) -> None:
    """A backend declared at the top level is the spec's own choice, not the
    deprecated default (#16672 review finding 3)."""
    from src.shared.python.model_appearance import (
        body_meshes,
        golfer_model_versions as gmv,
        hand_spec,
    )

    flat = {
        "hand_visual_backend": "skinned_human",
        "body_visual_backend": "skinned_cc0",
        "handedness": "right",
    }
    gmv.reset_deprecation_warnings()
    assert gmv.deprecated_parts(flat) == ()
    with caplog.at_level(logging.WARNING):
        assert hand_spec.resolve_hand_visual_backend(flat) == "skinned_human"
        assert body_meshes.resolve_body_visual_backend(flat) == "skinned_cc0"
    assert "deprecated" not in caplog.text


def test_a_flat_explicit_deprecated_backend_still_logs(caplog) -> None:
    """The new flat lookup must not silence a genuinely deprecated part."""
    from src.shared.python.model_appearance import (
        body_meshes,
        golfer_model_versions as gmv,
        hand_spec,
    )

    flat = {"hand_visual_backend": "capsule", "body_visual_backend": "loft"}
    gmv.reset_deprecation_warnings()
    assert {(part.field, part.value) for part in gmv.deprecated_parts(flat)} == {
        ("hand_visual_backend", "capsule"),
        ("body_visual_backend", "loft"),
    }
    with caplog.at_level(logging.WARNING):
        assert hand_spec.resolve_hand_visual_backend(flat) == "capsule"
        assert body_meshes.resolve_body_visual_backend(flat) == "loft"
    assert "'capsule'" in caplog.text and "'loft'" in caplog.text


def test_the_subject_block_outranks_a_flat_backend() -> None:
    """``subject`` is the documented home of the selector and wins over a flat key."""
    from src.shared.python.model_appearance import (
        golfer_model_versions as gmv,
        hand_spec,
    )

    spec = {
        "subject": {"hand_visual_backend": "capsule"},
        "hand_visual_backend": "skinned_human",
    }
    gmv.reset_deprecation_warnings()
    assert hand_spec.resolve_hand_visual_backend(spec) == "capsule"
    assert {(part.field, part.value) for part in gmv.deprecated_parts(spec)} == {
        ("hand_visual_backend", "capsule"),
        ("body_visual_backend", "loft"),
    }


def test_subject_handedness_outranks_and_is_not_masked_by_a_flat_one() -> None:
    """P0-1 (audit 3033): ``subject`` wins over the top level for handedness,
    exactly as it does for a backend, so an invalid ``subject.handedness``
    fails closed instead of being masked by a valid flat value."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv

    # Invalid subject handedness must not be masked by a valid flat one.
    with pytest.raises(ValueError, match="handedness"):
        gmv.resolve_backend(
            {"subject": {"handedness": "bogus"}, "handedness": "right"},
            "hand_visual_backend",
        )
    # The valid subject value wins over an invalid flat duplicate.
    assert (
        gmv.resolve_backend(
            {"subject": {"handedness": "left"}, "handedness": "bogus"},
            "hand_visual_backend",
        )
        == "capsule"
    )
    # An invalid flat handedness with no subject declaration still fails.
    with pytest.raises(ValueError, match="handedness"):
        gmv.resolve_backend({"handedness": "bogus"}, "hand_visual_backend")


@pytest.mark.parametrize("bad_subject", ["left", 42, ["left"], None])
def test_non_mapping_subject_fails_closed(bad_subject: object) -> None:
    """P0-2 (audit 3033): a non mapping ``subject`` is not silently coerced
    to an empty block on either the resolver or the deprecation lookup."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv

    spec = {"subject": bad_subject}
    with pytest.raises(TypeError, match="subject must be a mapping"):
        gmv.resolve_backend(spec, "hand_visual_backend")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="subject must be a mapping"):
        gmv.deprecated_parts(spec)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_revision", ["skinned_hand_wrists", 42, ["x"], None])
def test_non_mapping_spec_revision_fails_closed(bad_revision: object) -> None:
    """P0-2 (audit 3033): a non mapping ``spec_revision`` is not silently
    ignored as 'unrevised' on either entry point."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv

    spec = {"spec_revision": bad_revision}
    with pytest.raises(TypeError, match="spec_revision must be a mapping"):
        gmv.resolve_backend(spec, "hand_visual_backend")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="spec_revision must be a mapping"):
        gmv.deprecated_parts(spec)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "revised",
    [
        {"spec_revision": {"configuration": "skinned_hand_wrists"}},
        {"spec_revision_configuration": "skinned_hand_wrists"},
        {"subject": {"spec_revision_configuration": "skinned_hand_wrists"}},
    ],
)
def test_revised_spec_without_explicit_backend_is_not_deprecated(
    revised: dict, caplog
) -> None:
    """Audit 3033 follow-up / WP-1 blocking 1: a revised spec resolves to the
    current backends, so ``deprecated_parts`` must be empty and
    ``resolved_hand_spec`` must stay silent (no false capsule warning)."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv
    from src.shared.python.model_appearance import hand_spec

    gmv.reset_deprecation_warnings()
    assert gmv.deprecated_parts(revised) == ()
    with caplog.at_level(logging.WARNING):
        resolved = hand_spec.resolved_hand_spec(revised)
    assert resolved.visual_backend == "skinned_human"
    assert "deprecated" not in caplog.text
    # Consistency invariant: resolver and deprecation lookup agree.
    assert gmv.resolve_backend(revised, "hand_visual_backend") == "skinned_human"
    assert gmv.resolve_backend(revised, "body_visual_backend") == "skinned_cc0"


def test_deprecated_parts_fails_closed_like_resolve_backend() -> None:
    """Audit 3033 residual: ``deprecated_parts`` is the single source both
    entry points read, so an unknown backend or handedness must fail closed
    there too instead of being silently dropped (``resolve_backend`` already
    raises); a spec the resolver rejects must not look clean to the lookup."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv

    with pytest.raises(ValueError, match="bogus"):
        gmv.deprecated_parts({"subject": {"hand_visual_backend": "bogus"}})
    with pytest.raises(ValueError, match="bogus"):
        gmv.deprecated_parts({"body_visual_backend": "bogus"})
    with pytest.raises(ValueError, match="handedness"):
        gmv.deprecated_parts({"subject": {"handedness": "bogus"}})
    with pytest.raises(ValueError, match="handedness"):
        gmv.deprecated_parts({"handedness": "bogus"})
    with pytest.raises(ValueError, match="bogus"):
        gmv.warn_if_deprecated(
            {"subject": {"hand_visual_backend": "bogus"}}, "hand_visual_backend"
        )


def test_null_subject_backend_does_not_shadow_a_flat_declaration() -> None:
    """Audit 3033 residual: ``None`` means 'not declared' (the resolver's own
    ``_declared_backend`` contract), so a null in ``subject`` must not shadow
    a flat current backend and silently downgrade the spec to capsule."""
    from src.shared.python.model_appearance import golfer_model_versions as gmv

    spec = {
        "subject": {"hand_visual_backend": None, "handedness": None},
        "hand_visual_backend": "skinned_human",
        "handedness": "left",
    }
    gmv.reset_deprecation_warnings()
    assert gmv.resolve_backend(spec, "hand_visual_backend") == "skinned_human"
    assert {part.field for part in gmv.deprecated_parts(spec)} == {
        "body_visual_backend"
    }
    # A null subject handedness falls through to the flat value, so an
    # invalid flat handedness behind it still fails closed.
    with pytest.raises(ValueError, match="handedness"):
        gmv.resolve_backend(
            {"subject": {"handedness": None}, "handedness": "bogus"},
            "hand_visual_backend",
        )


def test_left_handed_compile_roundtrips_through_params_from_spec() -> None:
    """WP-1 blocking 2: the left-handed compile branch is exercised and
    ``params_from_spec(compile_full_body_spec(p)) == p`` for handedness=left."""
    from src.shared.python.humanoid_character_builder.spec_params import (
        SpecCharacterParameters,
        compile_full_body_spec,
        params_from_spec,
    )

    params = SpecCharacterParameters(handedness="left")
    document = compile_full_body_spec(params)
    assert "handedness_mirror" in document
    assert document["subject"]["handedness"] == "left"
    assert document["subject"]["hand_visual_backend"] == "skinned_human"
    assert document["subject"]["body_visual_backend"] == "skinned_cc0"
    assert params_from_spec(document) == params


def test_golfer_reference_specs_current_driver_and_iron7_beside_legacy() -> None:
    """DBC-15648-04: current-model driver and 7-iron reference specs exist
    (via the overlay reader) beside their preserved legacy parents."""
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_clubs,
        reference_spec,
    )

    data = json.loads(REF_SPECS_PATH.read_text(encoding="utf-8"))
    assert data["golfer_model_version"] == "full_body_skinned_flex_v2"
    assert reference_clubs() == ("driver", "iron7")
    for club in ("driver", "iron7"):
        document = reference_spec(club)
        assert _backends(document) == (
            "skinned_human",
            "skinned_cc0",
            "skinned_hand_wrists",
        )
        assert document["subject"].get("handedness", "right") == "right"
        parent = REPO_ROOT / data["specs"][club]["parent"]
        assert parent.is_file(), f"legacy parent must be preserved: {parent}"


def test_standing_holds_untouched() -> None:
    """DBC-15648-05: driver-head and capsuled-hand hold files have zero diff."""
    hold_paths: list[str] = []
    for pattern in (
        "**/driver-head-460cc.xml",
        "**/*capsuled-hand*",
        "**/*capsuled_hand*",
    ):
        for path in REPO_ROOT.glob(pattern):
            if path.is_file() and ".git" not in path.parts:
                hold_paths.append(path.relative_to(REPO_ROOT).as_posix())
    assert hold_paths, "Expected standing hold files in repository"
    res = subprocess.run(
        ["git", "status", "--porcelain", "--", *sorted(set(hold_paths))],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "", f"Standing hold files modified:\n{res.stdout}"
