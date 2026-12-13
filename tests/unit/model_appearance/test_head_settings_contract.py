"""HeadSettings enforces its contract on direct construction, not only JSON."""

from typing import Any, cast

import pytest

from src.shared.python.model_appearance.schema import HeadSettings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "x"),
        ("headwear", "hat"),
        ("hair_style", "mohawk"),
        ("hair_part", "middle"),
        ("eye_color", "green"),
        ("cap_style", "top_hat"),
        ("sizing", "height"),
    ],
)
def test_bounded_vocabularies_are_refused(field: str, value: str) -> None:
    """Reject unknown head vocabulary values built in Python."""
    with pytest.raises(ValueError, match=field):
        HeadSettings(**cast(Any, {field: value}))


@pytest.mark.parametrize("brim", [0.0, 0.05, 2.0, float("nan"), float("inf")])
def test_cap_brim_is_bounded_and_finite(brim: float) -> None:
    """Reject a cap brim outside the supported finite range."""
    with pytest.raises(ValueError, match="cap_brim"):
        HeadSettings(cap_brim=brim)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_scale_is_positive_and_finite(scale: float) -> None:
    """Reject a head scale that cannot draw a positive finite mesh."""
    with pytest.raises(ValueError, match="scale"):
        HeadSettings(scale=scale)


@pytest.mark.parametrize("ratio", [0.0, 0.05, 0.5, float("nan")])
def test_height_over_stature_is_bounded_and_finite(ratio: float) -> None:
    """Reject a stature ratio outside the anthropometric range."""
    with pytest.raises(ValueError, match="height_over_stature"):
        HeadSettings(height_over_stature=ratio)


def test_axes_must_be_known_and_distinct() -> None:
    """Reject unknown axes and a forward axis parallel to the up axis."""
    with pytest.raises(ValueError, match="axes"):
        HeadSettings(forward_axis="+w")
    with pytest.raises(ValueError, match="different axes"):
        HeadSettings(forward_axis="+x", up_axis="-x")


def test_cap_style_needs_the_cc0_mesh_head() -> None:
    """Keep the cap style on the CC0 head while the primitive cap stays usable."""
    with pytest.raises(ValueError, match="cc0_mesh"):
        HeadSettings(model="parametric", cap_style="baseball_cap")
    assert HeadSettings(model="parametric", headwear="cap").headwear == "cap"


def test_valid_contract_still_constructs() -> None:
    """Accept a fully specified valid head."""
    settings = HeadSettings(
        model="cc0_mesh",
        hair_style="swept_back",
        eye_color="hazel",
        cap_style="flat_cap",
        cap_brim=0.12,
        scale=1.25,
        sizing="segment_length",
        forward_axis="+y",
        up_axis="+z",
    )
    assert settings.cap_style == "flat_cap"
