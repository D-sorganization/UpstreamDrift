"""Spec section 3 acceptance table + section 4/8 cases for #17242."""

from __future__ import annotations

import dataclasses
import statistics
import time

import pytest

from src.shared.python.spine.locator_grammar import (
    MAX_LOCATOR_LENGTH,
    LocatorError,
    LocatorParse,
    is_valid_locator,
    parse_locator,
)

pytestmark = pytest.mark.unit

ACCEPTED = [
    ("Abstract (sentence 3)", {"qualifier": "sentence 3", "sentence_ref": 3}),
    ("Abstract: mean values", {"descriptor": "mean values"}),
    ("Results: lumbar range of motion", {"descriptor": "lumbar range of motion"}),
    ("Main text (Methods)", {"qualifier": "Methods"}),
    ("Table: stiffness, p. 4", {"descriptor": "stiffness", "page_start": 4}),
    (
        "Abstract, Results: peak force",
        {"descriptor": "peak force"},
    ),
    (
        "Results: hip extension, pp. 44-46",
        {"descriptor": "hip extension", "page_start": 44, "page_end": 46},
    ),
    ("Appendix A: readiness scores", {"descriptor": "readiness scores"}),
    (
        "Discussion (paragraph 2): gait outcomes",
        {"qualifier": "paragraph 2", "descriptor": "gait outcomes"},
    ),
    (
        "Methods: participant flow - screening",
        {"descriptor": "participant flow - screening"},
    ),
]
REGIONS = {
    "Abstract, Results: peak force": ("Abstract", "Results"),
    "Main text (Methods)": ("Main text",),
    "Appendix A: readiness scores": ("Appendix A",),
}


@pytest.mark.parametrize(("text", "kwargs"), ACCEPTED)
def test_section3_accepted_rows_parse_exactly(text, kwargs):
    expected = LocatorParse(
        regions=REGIONS.get(text, (text.split(":")[0].split(" (")[0],)), **kwargs
    )
    assert parse_locator(text) == expected


def test_boundary_and_golden_locators():
    assert parse_locator("A" * 200).regions == ("A" * 200,)
    for text in ("Results", "Table 2", "Table 2a", "Abstract"):
        assert parse_locator(text).render() == text


@pytest.mark.parametrize(("text", "_kwargs"), ACCEPTED)
def test_round_trip_idempotent(text, _kwargs):
    parsed = parse_locator(text)
    assert parse_locator(parsed.render()) == parsed
    assert parse_locator(parsed.render()).render() == parsed.render()


def test_trailing_sentence_ref():
    parsed = parse_locator("Results: peak force sentence 2")
    assert parsed.sentence_ref == 2
    assert parse_locator(parsed.render()) == parsed


def _reason(value: object) -> str:
    with pytest.raises(LocatorError) as excinfo:
        parse_locator(value)  # type: ignore[arg-type]
    return excinfo.value.reason


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("   ", "empty"),
        ("", "empty"),
        ("Results:\nrange of motion", "control character"),
        ("Res\x00ults: peak force", "control character"),
        ("Results\u200f: peak force", "control character"),
        ("p. 4", "missing region"),
        ("pp. 44-46", "missing region"),
        ("sentence 3", "missing region"),
        ("Results: stiffness, p. four", "malformed page ref"),
        ("Results: stiffness, p. 4.5", "malformed page ref"),
        pytest.param("A" * (MAX_LOCATOR_LENGTH + 1), "length cap", id="over-cap"),
        pytest.param("A" * 1_000_001, "length cap", id="megabyte"),
    ],
)
def test_refusal_reasons(value, reason):
    assert _reason(value) == reason


@pytest.mark.parametrize(
    "value",
    [
        ":foo",
        "/bar",
        "Results: a: b",
        "Results (Methods",
        "Results ((Methods))",
        "Results: stiffness, volume",
        "Table//// stiffness",
        "Results: -leading hyphen descriptor",
        "-Results: peak force",
        "Results:: peak force",
        "Main\u00a0text: peak force",
    ],
)
def test_malformed_refused(value):
    with pytest.raises(LocatorError):
        parse_locator(value)


def test_wrong_types_refused_naming_type():
    assert "NoneType" in _reason(None)
    assert _reason(None) != "empty"
    assert "bool" in _reason(True)
    for value in (42, 4.5, float("nan"), float("inf"), ["Results"]):
        assert type(value).__name__ in _reason(value)


def test_is_valid_locator_never_raises():
    assert is_valid_locator("Abstract: mean values") is True
    assert is_valid_locator("p. 4") is False
    assert is_valid_locator(None) is False
    assert is_valid_locator(True) is False


@pytest.mark.parametrize(
    "make",
    [
        lambda: LocatorParse(regions=()),
        lambda: LocatorParse(regions=("Results",), page_start=True),  # type: ignore[arg-type]
        lambda: LocatorParse(regions=("Results",), page_start=46, page_end=44),
        lambda: LocatorParse(regions=("Results",), descriptor="a/b"),
    ],
)
def test_forged_records_refused(make):
    with pytest.raises(ValueError):
        make()


def test_forged_record_reparse_detected():
    genuine = parse_locator("Table: stiffness, p. 4")
    forged = dataclasses.replace(genuine, page_start=99)
    assert parse_locator(forged.render()) != genuine


def _median_seconds(fn, runs: int = 5) -> float:
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        try:
            fn()
        except LocatorError:
            pass
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def test_finding2_input_under_budget():
    adversarial = "table" + "/" * 2000 + " "
    _median_seconds(lambda: parse_locator("Abstract: mean values"), runs=1)
    adv = _median_seconds(lambda: parse_locator(adversarial))
    base = _median_seconds(lambda: parse_locator("Abstract: mean values"))
    assert adv < 1.0 and adv < 50 * base
    assert _reason(adversarial) == "length cap"


@pytest.mark.parametrize(
    "adversarial",
    [
        "table" + "/" * 500 + " ",
        "Results: p." + "9" * 500,
        "(" * 500,
        "Table" + ":" * 500,
        "A" * 500 + "/" * 400,
    ],
    ids=["slash-run", "digit-run", "paren-run", "colon-run", "mixed-run"],
)
def test_within_cap_adversarial_fast_and_refused(adversarial):
    _median_seconds(lambda: parse_locator("Abstract: mean values"), runs=1)
    adv = _median_seconds(lambda: parse_locator(adversarial))
    base = _median_seconds(lambda: parse_locator("Abstract: mean values"))
    assert adv < 1.0 and adv < 50 * base
    assert not is_valid_locator(adversarial)


@pytest.mark.parametrize(
    "value",
    [
        "Results: x, p. \u00b2",
        "Results: x, p. \u0664",
        "Results (sentence \u00b2)",
        "Results sentence \u00b2",
    ],
)
def test_non_ascii_digits_refused_typed(value):
    assert is_valid_locator(value) is False
    with pytest.raises(LocatorError):
        parse_locator(value)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Results, p. 4", LocatorParse(regions=("Results",), page_start=4)),
        ("Table 2, p. 4", LocatorParse(regions=("Table 2",), page_start=4)),
        (
            "Abstract, Results, pp. 4-6 sentence 2",
            LocatorParse(
                regions=("Abstract", "Results"),
                page_start=4,
                page_end=6,
                sentence_ref=2,
            ),
        ),
        ("Results sentence 2", LocatorParse(regions=("Results",), sentence_ref=2)),
        (
            "Main text (Methods) sentence 2",
            LocatorParse(regions=("Main text",), qualifier="Methods", sentence_ref=2),
        ),
        (
            "Abstract (sentence 3), p. 4",
            LocatorParse(
                regions=("Abstract",),
                qualifier="sentence 3",
                sentence_ref=3,
                page_start=4,
            ),
        ),
    ],
)
def test_optional_parts_parse_and_round_trip(text, expected):
    assert parse_locator(text) == expected
    assert parse_locator(expected.render()) == expected


def test_single_page_range_is_normalised():
    parsed = parse_locator("Results (a): b, pp. 4-4")
    assert parsed.page_end is None
    assert parse_locator(parsed.render()) == parsed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"qualifier": "sentence 3"},
        {"qualifier": "sentence 3", "sentence_ref": 4},
        {"descriptor": "x sentence 3"},
        {"descriptor": "sentence 3"},
        {"regions": ("Results sentence 2",)},
        {"regions": (4,)},
        {"regions": ("a" * MAX_LOCATOR_LENGTH, "b")},
    ],
)
def test_inconsistent_records_refused(kwargs):
    with pytest.raises(LocatorError):
        LocatorParse(**{"regions": ("Results",), **kwargs})


@pytest.mark.parametrize("qualifier", [None, "Methods", "sentence 3"])
@pytest.mark.parametrize("descriptor", [None, "mean values"])
@pytest.mark.parametrize("pages", [(None, None), (4, None), (4, 4), (4, 6)])
@pytest.mark.parametrize("sentence_ref", [None, 3])
def test_every_accepted_record_round_trips(qualifier, descriptor, pages, sentence_ref):
    if qualifier == "sentence 3" and sentence_ref is None:
        pytest.skip("inconsistent record, refused above")
    record = LocatorParse(
        regions=("Abstract", "Results"),
        qualifier=qualifier,
        descriptor=descriptor,
        page_start=pages[0],
        page_end=pages[1],
        sentence_ref=sentence_ref,
    )
    assert parse_locator(record.render()) == record


@pytest.mark.parametrize(
    "value",
    [
        "sentence 0",
        "Results: sentence 0",
        "Results: x sentence 2, p. 4",
        "Results: x sentence 2, pp. 4-6",
        "Results sentence 2, p. 4",
        "Results:\u2028range of motion",
        "Results:\u2029range of motion",
        "Results:\u2003range of motion",
    ],
)
def test_second_review_locators_refused(value):
    assert is_valid_locator(value) is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"regions": ("sentence 0",)},
        {"regions": ("Sentence 0",)},
        {"regions": ("sentence foo",)},
        {"regions": ("sentence foo",), "descriptor": "bar"},
        {"descriptor": "sentence 0"},
    ],
)
def test_second_review_records_refused(kwargs):
    with pytest.raises(LocatorError):
        LocatorParse(**{"regions": ("Results",), **kwargs})
