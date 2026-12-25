"""Pre-registration rules, sign-off pin and resolution (issue #17177).

No test here may require the committed document to be a draft: the repository
owner may sign it at any time.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import PreRegistrationError
from src.shared.python.prediction_validation.gate_statistics import minimum_draws
from src.shared.python.prediction_validation.open_data.kinematic_features import (
    PEAK_PROMINENCE_FRACTION,
)
from src.shared.python.prediction_validation.outcome_chain import GripDrivenShaftPlant
from src.shared.python.prediction_validation.preregistration import (
    BASELINES,
    DEFAULT_PREREGISTRATION_PATH,
    METRICS,
    PREREGISTRATION_SCHEMA_NAME,
    PreRegistration,
    load_preregistration,
    signed_document,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.schema_validation import (
    load_schema,
    validate_document,
)
from src.shared.python.prediction_validation.vocabulary import (
    EvidenceRung,
    SplitMode,
)
from tests.unit.prediction_validation.scoring_fixtures import (
    SPLIT,
    registration_document,
)
from tests.unit.prediction_validation.test_outcome_chain import make_case

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.unit

SPLIT_DIGEST = SPLIT.split_digest


def committed() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        DEFAULT_PREREGISTRATION_PATH.read_text(encoding="utf-8")
    )
    return document


def draft() -> dict[str, Any]:
    """Return the fixture draft, which does not follow the owner's choices."""
    return registration_document(("club_speed", "carry_distance"))


def signed() -> dict[str, Any]:
    return signed_document(
        draft(), signed_by="Rowan Achterberg", signed_on="2026-12-24"
    )


def repeatability(document: dict[str, Any], value: float = 0.5) -> dict[str, float]:
    return dict.fromkeys(document["scored_quantities"], value)


def resolve(
    document: dict[str, Any],
    rung: str = "open_data",
    sds: dict[str, float] | None = None,
) -> ScoringProtocol:
    values = repeatability(document) if sds is None else sds
    freedom = dict.fromkeys(values, 12) if rung == "paired_study" else None
    return PreRegistration.from_dict(document).resolve(
        rung, SPLIT_DIGEST, values, degrees_of_freedom=freedom
    )


def leaves(node: Any, path: tuple[Any, ...] = ()) -> list[tuple[tuple[Any, ...], Any]]:
    """Return every ``(path, value)`` below ``node``."""
    if not isinstance(node, Mapping):
        return [(path, node)]
    return [leaf for key in node for leaf in leaves(node[key], (*path, key))]


def edited(document: dict[str, Any], *path: Any, value: Any) -> dict[str, Any]:
    """Return a copy with the value at ``path`` replaced."""
    result = copy.deepcopy(document)
    node: Any = result
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return result


def test_committed_document_is_valid_and_self_consistent() -> None:
    validate_document(PREREGISTRATION_SCHEMA_NAME, committed())
    record = load_preregistration()
    assert record.is_signed == (record.sign_off.status == "signed")
    assert set(record.baselines) == BASELINES
    assert all(rule.id and rule.rule for rule in record.exclusions)


def test_schema_is_valid_and_agrees_with_the_code() -> None:
    schema = load_schema(PREREGISTRATION_SCHEMA_NAME)
    jsonschema.Draft202012Validator.check_schema(schema)
    properties = schema["properties"]
    assert set(properties["metrics"]["items"]["enum"]) == METRICS
    assert set(properties["baselines"]["items"]["enum"]) == BASELINES
    rung = schema["$defs"]["rung"]["properties"]
    assert set(rung["split_mode"]["enum"]) == set(SplitMode)


def test_committed_values_match_the_implementation() -> None:
    record = load_preregistration()
    registered = record.kinematic_regression.peak_prominence_fraction
    assert registered == PEAK_PROMINENCE_FRACTION
    # A quantity the plant cannot predict would make a paired study unpassable.
    plant = GripDrivenShaftPlant(make_case())
    assert set(record.scored_quantities) <= set(plant.outcome_quantities)


def test_every_registered_rung_resolves_with_its_own_minimums() -> None:
    # Review finding 14: a document could be signed that no run could resolve.
    record = load_preregistration()
    sds = dict.fromkeys(record.scored_quantities, 0.5)
    for name, rule in record.rungs.items():
        paired = name == "paired_study"
        protocol = record.resolve(
            name,
            SPLIT_DIGEST,
            sds,
            smallest_reference_count=10,
            degrees_of_freedom=dict.fromkeys(sds, 12) if paired else None,
        )
        gates = protocol.gates
        assert (gates.min_units, gates.min_clusters) == (
            rule.min_units,
            rule.min_clusters,
        )
        assert gates.coverage_band_draws >= minimum_draws(
            protocol.quantity_band_confidence
        )


def test_schema_and_code_refuse_the_same_small_counts() -> None:
    # Review finding 14: the smallest value the schema admits must also load.
    schema = load_schema(PREREGISTRATION_SCHEMA_NAME)
    rung = schema["$defs"]["rung"]["properties"]
    draws = schema["properties"]["gates"]["properties"]["coverage_band_draws"]
    for path, minimum in (
        (("rungs", "open_data", "min_units"), rung["min_units"]["minimum"]),
        (("rungs", "open_data", "min_clusters"), rung["min_clusters"]["minimum"]),
        (("gates", "coverage_band_draws"), draws["minimum"]),
    ):
        one = registration_document()
        smallest = edited(one, *path, value=minimum)
        assert resolve(smallest, "open_data")
        with pytest.raises(PreRegistrationError, match="malformed"):
            PreRegistration.from_dict(edited(one, *path, value=minimum - 1))


def test_too_few_draws_for_all_quantities_are_refused_at_load() -> None:
    # 4000 draws serve one quantity at 95 %; two quantities need 97.5 % each.
    few = {"gates__coverage_band_draws": 4000}
    assert PreRegistration.from_dict(registration_document(**few))
    two = registration_document(("club_speed", "carry_distance"), **few)
    with pytest.raises(PreRegistrationError, match="draws"):
        PreRegistration.from_dict(two)


def test_correlation_rule_uses_the_smallest_calibration_mean() -> None:
    path = ("rungs", "open_data", "within_cluster_correlation")
    record = PreRegistration.from_dict(
        edited(draft(), *path, value="shared_calibration_mean")
    )
    sds = repeatability(draft())
    protocol = record.resolve(
        "open_data", SPLIT_DIGEST, sds, smallest_reference_count=4
    )
    assert protocol.gates.within_cluster_correlation == pytest.approx(1 / (1 + 4))
    with pytest.raises(PreRegistrationError, match="shot count"):
        record.resolve("open_data", SPLIT_DIGEST, sds)


def test_declared_membership_is_pinned_only_for_declared_splits() -> None:
    document = edited(
        draft(), "rungs", "open_data", "split_mode", value="within_subject"
    )
    with pytest.raises(PreRegistrationError, match="split_digest"):
        PreRegistration.from_dict(document)
    document["rungs"]["open_data"]["split_digest"] = None
    assert PreRegistration.from_dict(document)


@pytest.mark.parametrize(
    ("path", "value"),
    [leaf for leaf in leaves(draft()) if type(leaf[1]) is float],
    ids=lambda item: ".".join(item) if isinstance(item, tuple) else None,
)
def test_number_spelling_never_changes_the_identity(
    path: tuple[str, ...], value: float
) -> None:
    # Review finding 16: 1 and 1.0 are the same rule. Values that cannot be whole
    # are only checked to be stored as floats.
    whole = 1 if path[-1] != "within_cluster_correlation" else 0
    try:
        spelled = [
            PreRegistration.from_dict(edited(draft(), *path, value=number))
            for number in (whole, float(whole))
        ]
    except PreRegistrationError:
        assert 0.0 < value < 1.0
        return
    assert spelled[0].body_digest() == spelled[1].body_digest()


def test_draft_verifies_and_round_trips() -> None:
    record = PreRegistration.from_dict(draft())
    record.verify_pin()
    assert not record.is_signed
    assert record.to_dict() == draft()
    assert PreRegistration.from_dict(record.to_dict()) == record


def test_body_digest_covers_everything_but_the_sign_off() -> None:
    base = PreRegistration.from_dict(draft()).body_digest()
    assert PreRegistration.from_dict(signed()).body_digest() == base
    for path, value in (
        (("status_note",), "changed"),
        (("rationale", "split"), "changed"),
        (("exclusions", 0, "rule"), "changed"),
        (("split", "seed"), 1),
        (("rungs", "paired_study", "min_units"), 13),
    ):
        changed = PreRegistration.from_dict(edited(draft(), *path, value=value))
        assert changed.body_digest() != base, path


def test_body_digest_ignores_number_spelling() -> None:
    respelled = edited(draft(), "kinematic_regression", "ridge_lambda", value=1)
    assert (
        PreRegistration.from_dict(respelled).body_digest()
        == PreRegistration.from_dict(draft()).body_digest()
    )


def test_signed_copy_verifies_and_resolves_as_signed() -> None:
    source = draft()
    document = signed_document(
        source, signed_by="Rowan Achterberg", signed_on="2026-12-24"
    )
    assert source == draft(), "the input must not be mutated"
    record = PreRegistration.from_dict(document)
    assert record.is_signed
    protocol = resolve(document, "paired_study")
    assert protocol.signed
    assert protocol.scoring_blockers() == ()
    assert protocol.preregistration_digest == record.body_digest()


def test_signed_copy_with_edited_body_is_refused() -> None:
    document = edited(
        signed(), "thresholds", "club_speed", "accuracy_multiplier", value=3.0
    )
    record = PreRegistration.from_dict(document)
    assert not record.is_signed
    with pytest.raises(PreRegistrationError, match="body changed"):
        record.verify_pin()
    for rung in ("synthetic", "open_data", "paired_study"):
        with pytest.raises(PreRegistrationError, match="body changed"):
            resolve(document, rung)


@pytest.mark.parametrize("name", ["signed_by", "signed_on", "pinned_digest"])
def test_signed_without_a_field_is_refused(name: str) -> None:
    record = PreRegistration.from_dict(edited(signed(), "sign_off", name, value=None))
    assert not record.is_signed
    with pytest.raises(PreRegistrationError, match=name):
        record.verify_pin()


@pytest.mark.parametrize("name", ["signed_by", "signed_on", "pinned_digest"])
def test_draft_with_a_stray_sign_off_value_is_refused(name: str) -> None:
    value = signed()["sign_off"][name]
    document = edited(draft(), "sign_off", name, value=value)
    with pytest.raises(PreRegistrationError, match=name):
        PreRegistration.from_dict(document).verify_pin()
    with pytest.raises(PreRegistrationError, match=name):
        resolve(document, "synthetic")


@pytest.mark.parametrize(
    ("signed_by", "signed_on"),
    [
        ("", "2026-12-24"),
        ("  ", "2026-12-24"),
        ("Rowan Achterberg", "24/12/2026"),
        ("Rowan Achterberg", "2026-02-30"),
    ],
)
def test_invalid_signature_is_refused(signed_by: str, signed_on: str) -> None:
    with pytest.raises(PreRegistrationError):
        signed_document(draft(), signed_by=signed_by, signed_on=signed_on)


def test_load_refuses_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "document.json"
    with pytest.raises(PreRegistrationError, match="cannot read"):
        load_preregistration(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(PreRegistrationError, match="cannot read"):
        load_preregistration(path)
    tampered = edited(signed(), "interval_level", value=0.5)
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PreRegistrationError, match="body changed"):
        load_preregistration(path)
    path.write_text(json.dumps(signed()), encoding="utf-8")
    assert load_preregistration(path).is_signed


def test_load_refuses_a_repeated_key(tmp_path: Path) -> None:
    text = json.dumps(draft()).replace(
        '"interval_level": 0.9', '"interval_level": 0.5, "interval_level": 0.9'
    )
    assert text.count('"interval_level": 0.5') == 1
    path = tmp_path / "document.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PreRegistrationError, match="repeated key"):
        load_preregistration(path)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("extra",), 1),
        (("split", "extra"), 1),
        (("sign_off", "extra"), 1),
        (("schema",), "ud-prediction-preregistration/v2"),
        (("scored_quantities",), ["hip_torque"]),
        (("scored_quantities",), ["club_speed"]),
        (("scored_quantities",), []),
        (("metrics",), ["r_squared"]),
        (("baselines",), ["no_change"]),
        (("baselines",), ["no_change", "no_change"]),
        (("baselines",), ["no_change", "kinematic_regression", "mean"]),
        (("kinematic_regression", "fit_on"), "all"),
        (("kinematic_regression", "ridge_lambda"), -1.0),
        (("kinematic_regression", "features"), []),
        (("interval_level",), 1.0),
        (("interval_level",), 0.0),
        (("interval_level",), math.nan),
        (("split", "held_out_fraction"), 1.0),
        (("rungs", "open_data", "split_mode"), "random"),
        (("rungs", "open_data", "split_digest"), "none"),
        (("rungs", "open_data", "within_cluster_correlation"), 1.5),
        (("rungs", "open_data", "within_cluster_correlation"), "guess"),
        (("split", "seed"), -1),
        (("split", "seed"), 1.0),
        (("exclusions",), []),
        (("exclusions", 0, "rule"), "  "),
        (("exclusions", 1, "id"), "missing"),
        (("thresholds", "hip_torque"), {}),
        (("thresholds", "club_speed", "accuracy_multiplier"), 0.0),
        (("thresholds", "club_speed", "repeatability_source"), "synthetic_known"),
        (("thresholds", "club_speed", "repeatability_source"), "declared"),
        (("thresholds", "club_speed", "repeatability_sd"), 0.4),
        (("gates", "bootstrap_resamples"), 2000),
        (("gates", "coverage_band_draws"), 100),
        (("gates", "coverage_band_seed"), -1),
        (("gates", "baseline_test_confidence"), 1.0),
        (("gates", "max_interval_width_ratio"), 0.5),
        (("kinematic_regression", "peak_prominence_fraction"), 1.0),
        (("gates", "coverage_band_confidence"), 1.0),
        (("rungs", "bench"), {}),
        (("rungs", "open_data", "min_units"), 0),
        (("rungs", "open_data", "min_clusters"), 1),
        (("rationale", "split"), ""),
        (("sign_off", "status"), "approved"),
    ],
)
def test_malformed_rules_are_refused(path: tuple[Any, ...], value: Any) -> None:
    with pytest.raises(PreRegistrationError, match="malformed"):
        PreRegistration.from_dict(edited(draft(), *path, value=value))


@pytest.mark.parametrize("name", sorted(draft()))
def test_every_top_level_key_is_required(name: str) -> None:
    document = draft()
    del document[name]
    with pytest.raises(PreRegistrationError, match="malformed"):
        PreRegistration.from_dict(document)


def test_draft_resolves_unblocked_only_for_the_synthetic_rung() -> None:
    synthetic = resolve(draft(), "synthetic")
    assert not synthetic.signed
    assert synthetic.scoring_blockers() == ()
    assert {t.repeatability_source for t in synthetic.thresholds} == {"synthetic_known"}
    for rung in ("open_data", "paired_study"):
        protocol = resolve(draft(), rung)
        assert not protocol.signed
        assert protocol.scoring_blockers()


def test_resolve_copies_the_registered_values() -> None:
    document = draft()
    protocol = resolve(document, "open_data")
    rung = document["rungs"]["open_data"]
    assert protocol.evidence_rung is EvidenceRung.OPEN_DATA
    assert protocol.split_digest == SPLIT_DIGEST
    assert protocol.scored_quantities == tuple(document["scored_quantities"])
    assert protocol.gates.min_units == rung["min_units"]
    assert protocol.gates.min_clusters == rung["min_clusters"]
    for name, value in document["gates"].items():
        expected = tuple(value) if isinstance(value, list) else value
        assert getattr(protocol.gates, name) == expected
    assert (protocol.scored_unit, protocol.cluster) == (
        rung["scored_unit"],
        rung["cluster"],
    )
    threshold = protocol.threshold_for("club_speed")
    assert threshold.repeatability_sd == 0.5
    assert threshold.repeatability_source == "calibration_within_subject_sd"


@pytest.mark.parametrize("rung", ["synthetic", "open_data"])
@pytest.mark.parametrize("value", [None, 0.0, -1.0, math.nan, math.inf, True, "0.5"])
def test_resolve_refuses_an_unusable_repeatability(rung: str, value: Any) -> None:
    document = draft()
    sds: dict[str, Any] = repeatability(document) | {"club_speed": value}
    if value is None:
        del sds["club_speed"]
    with pytest.raises(PreRegistrationError, match="club_speed"):
        resolve(document, rung, sds)


def test_declared_repeatability_comes_from_the_document() -> None:
    rule = {
        "repeatability_source": "declared",
        "repeatability_sd": 0.25,
        "accuracy_multiplier": 2.0,
    }
    document = edited(draft(), "thresholds", "club_speed", value=rule)
    others = repeatability(document)
    declared = resolve(document, "open_data", others).threshold_for("club_speed")
    assert (declared.repeatability_sd, declared.repeatability_source) == (
        0.25,
        "declared",
    )
    known = resolve(document, "synthetic", others).threshold_for("club_speed")
    assert (known.repeatability_sd, known.repeatability_source) == (
        0.5,
        "synthetic_known",
    )
    del others["club_speed"]
    assert resolve(document, "open_data", others)
    with pytest.raises(PreRegistrationError, match="club_speed"):
        resolve(document, "synthetic", others)


@pytest.mark.parametrize("rung", ["bench", "unknown"])
def test_resolve_refuses_an_unregistered_rung(rung: str) -> None:
    with pytest.raises(PreRegistrationError, match="rung"):
        resolve(signed(), rung)


def test_resolve_refuses_a_malformed_split_digest() -> None:
    record = PreRegistration.from_dict(draft())
    with pytest.raises(PreRegistrationError, match="split_digest"):
        record.resolve("synthetic", "none", repeatability(draft()))


def test_rules_cannot_be_changed_after_loading() -> None:
    thresholds: Any = PreRegistration.from_dict(draft()).thresholds
    with pytest.raises(TypeError):
        thresholds["club_speed"] = None
