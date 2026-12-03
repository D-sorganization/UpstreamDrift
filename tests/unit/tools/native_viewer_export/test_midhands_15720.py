"""Midhands equivalent force and couple of both hands on the club (#15720)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.force_overlay.glyphs import (
    ArrowGlyph,
    ForceGlyphStyle,
    TorqueArcGlyph,
)
from src.shared.python.force_overlay.palette import hex_to_rgba
from src.shared.python.simulation_backends.hand_force_split import (
    HANDS,
    HandWrench,
    HandWrenchSplit,
)
from src.tools.native_viewer_export import cli
from src.tools.native_viewer_export.midhands import (
    MIDHANDS_SETTINGS_PATH,
    compare_glyphs,
    compare_key,
    equivalent_wrench,
    load_midhands_settings,
    midhands_glyphs,
    midhands_key,
)
from src.tools.native_viewer_export.ztcf_feed import (
    HAND_CHOICES,
    hand_styles,
    hands_colour_key,
    hands_of,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
BASE = ["--bundle", "b.npz", "--out", "o", "--swing", "s"]


def _random_wrenches(seed: int):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(2, 3)),
        rng.normal(size=(2, 3)) * 100,
        rng.normal(size=(2, 3)) * 10,
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_equivalent_wrench_is_the_sum_force_and_the_midpoint_couple(
    seed: int,
) -> None:
    (p_lead, p_trail), (f_lead, f_trail), (m_lead, m_trail) = _random_wrenches(seed)
    mid, force, couple = equivalent_wrench(
        [p_lead, p_trail], [f_lead, f_trail], [m_lead, m_trail]
    )
    p_mid = (p_lead + p_trail) / 2
    np.testing.assert_allclose(mid, p_mid)
    np.testing.assert_allclose(force, f_lead + f_trail)
    lever = np.cross(p_lead - p_mid, f_lead) + np.cross(p_trail - p_mid, f_trail)
    np.testing.assert_allclose(couple, m_lead + m_trail + lever)
    # the same moment about another point as the two hand wrenches
    probe = np.array([0.3, -1.2, 2.0])
    about_probe = (
        m_lead
        + m_trail
        + np.cross(p_lead - probe, f_lead)
        + np.cross(p_trail - probe, f_trail)
    )
    np.testing.assert_allclose(couple + np.cross(mid - probe, force), about_probe)


def test_the_ztcf_and_zvcf_equivalents_add_up_to_the_total_case() -> None:
    from src.tools.native_viewer_export.midhands import case_wrench

    split = _split()
    _, f_z, m_z = case_wrench(split, "ztcf")
    _, f_v, m_v = case_wrench(split, "zvcf")
    _, f_t, m_t = case_wrench(split, "total")
    np.testing.assert_allclose(f_z, [0, 0, 200.0])  # drift incl. gravity only
    np.testing.assert_allclose(f_v, 0.0, atol=1e-12)  # applied torques only
    np.testing.assert_allclose(f_z + f_v, f_t)
    np.testing.assert_allclose(m_z + m_v, m_t)


def test_bad_shapes_or_non_finite_values_are_refused() -> None:
    with pytest.raises(ValueError, match="shape"):
        equivalent_wrench(np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        equivalent_wrench(np.full((2, 3), np.nan), np.zeros((2, 3)), np.zeros((2, 3)))


def _split() -> HandWrenchSplit:
    def hw(p, f, t):
        return HandWrench(np.array([p]), np.array([f]), np.array([t]))

    lead = {
        "ztcf": hw((0, 0.05, 1), (0, 0, 100.0), (0, 0, 0)),
        "zvcf": hw((0, 0.05, 1), (200.0, 0, 0), (0, 0, 0)),
    }
    trail = {
        "ztcf": hw((0, -0.05, 1), (0, 0, 100.0), (0, 0, 0)),
        "zvcf": hw((0, -0.05, 1), (-200.0, 0, 0), (0, 0, 0)),
    }
    return HandWrenchSplit({"lead": lead, "trail": trail})


STYLE = ForceGlyphStyle(
    force_scale_m_per_n=0.001, torque_scale_m_per_nm=0.01, max_length_m=3.0
)


def test_each_case_draws_its_equivalent_force_and_couple_in_the_settings_colour() -> (
    None
):
    settings = load_midhands_settings()
    ztcf = midhands_glyphs(_split(), "ztcf", STYLE, settings)
    (arrow,) = (g for g in ztcf if isinstance(g, ArrowGlyph))
    np.testing.assert_allclose(np.subtract(arrow.tip_m, arrow.tail_m), [0, 0, 0.2])
    np.testing.assert_allclose(arrow.tail_m, [0, 0, 1])
    assert not any(isinstance(g, TorqueArcGlyph) for g in ztcf)  # no couple
    zvcf = midhands_glyphs(_split(), "zvcf", STYLE, settings)
    assert not any(isinstance(g, ArrowGlyph) for g in zvcf)  # pure push-pull
    (arc,) = (g for g in zvcf if isinstance(g, TorqueArcGlyph))
    assert arc.magnitude == pytest.approx(20.0)
    total = midhands_glyphs(_split(), "total", STYLE, settings)
    assert {type(g) for g in total} == {ArrowGlyph, TorqueArcGlyph}
    for g in total:
        assert g.rgba == pytest.approx(settings.rgba("total"))
    assert arrow.rgba == pytest.approx(settings.rgba("ztcf"))
    assert arc.rgba == pytest.approx(settings.rgba("zvcf"))
    with pytest.raises(ValueError, match="case"):
        midhands_glyphs(_split(), "sideways", STYLE, settings)


def test_the_key_names_the_case_and_the_settings_are_validated(tmp_path) -> None:
    settings = load_midhands_settings()
    ((text, rgb),) = midhands_key("zvcf", settings)
    assert "ZVCF" in text and "midpoint" in text.lower()
    assert settings.key_text in text
    assert rgb == tuple(round(255 * c) for c in settings.rgba("zvcf")[:3])
    doc = json.loads(MIDHANDS_SETTINGS_PATH.read_text(encoding="utf-8"))
    no_key = {k: v for k, v in doc.items() if k != "key_text"}
    (tmp_path / "k.json").write_text(json.dumps(no_key), encoding="utf-8")
    with pytest.raises(ValueError, match="key_text"):
        load_midhands_settings(tmp_path / "k.json")
    doc["case_hex"]["zvcf"] = "yellow"
    bad = tmp_path / "m.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="case_hex"):
        load_midhands_settings(bad)


def test_the_hands_flag_offers_the_midhands_equivalent() -> None:
    assert "midhands" in HAND_CHOICES
    assert hands_of("midhands") == ()
    args = cli.build_parser().parse_args([*BASE, "--ztcf-zvcf-hands", "midhands"])
    assert args.ztcf_zvcf_hands == "midhands"


def test_the_feed_draws_extra_couple_arcs_as_torque_arcs() -> None:
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed
    from src.shared.python.force_overlay.contracts import ForceTorqueFrame

    extra = midhands_glyphs(_split(), "total", STYLE)
    feed = OverlayFeed(
        lambda _i: ForceTorqueFrame(0.0, "t", ()), extra_arrows=lambda _i: extra
    )
    glyphs = feed.glyphs_at(0)
    assert len(glyphs.arrows) == 1 and len(glyphs.torque_arcs) == 1


def test_the_overlay_draws_the_midhands_case_with_its_key(monkeypatch) -> None:
    from src.shared.python.force_overlay.contracts import ForceTorqueFrame
    from src.tools.native_viewer_export import overlay, ztcf_feed
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed

    monkeypatch.setattr(
        ztcf_feed, "split_glyphs", lambda _swing, draw: lambda _i: draw(_split())
    )
    feed = OverlayFeed(lambda _i: ForceTorqueFrame(0.0, "t", ()))
    opts = overlay.OverlayOptions(ztcf_hands="midhands", ztcf_view="zvcf")
    out = overlay._with_ztcf_zvcf(feed, object(), STYLE, opts)
    assert out.colour_key == midhands_key("zvcf")
    assert "midpoint" in out.extra_legend
    (arc,) = out.extra_arrows(0)
    assert isinstance(arc, TorqueArcGlyph)
    # the arrow gain lengthens the couple too: it is tens of N m
    gained = overlay.OverlayOptions(
        ztcf_hands="midhands", ztcf_view="zvcf", ztcf_arrow_gain=2.0
    )
    (big,) = overlay._with_ztcf_zvcf(feed, object(), STYLE, gained).extra_arrows(0)
    assert big.radius_m == pytest.approx(2 * arc.radius_m)
    tip_to_tail = overlay.OverlayOptions(ztcf_hands="midhands")
    with pytest.raises(ValueError, match="midhands"):
        overlay._with_ztcf_zvcf(feed, object(), STYLE, tip_to_tail)


def test_the_hands_flag_offers_the_compare_mode() -> None:
    assert "compare" in HAND_CHOICES
    assert hands_of("compare") == HANDS
    args = cli.build_parser().parse_args([*BASE, "--ztcf-zvcf-hands", "compare"])
    assert args.ztcf_zvcf_hands == "compare"


def test_compare_draws_each_hand_beside_the_equivalent() -> None:
    """Per-hand arrows in the hand colours plus the midhands glyph in the
    case colour, identical to each mode drawn alone."""
    settings = load_midhands_settings()
    glyphs = compare_glyphs(_split(), "zvcf", STYLE, settings, "force")
    single = midhands_glyphs(_split(), "zvcf", STYLE, settings)
    (arc,) = (g for g in glyphs if isinstance(g, TorqueArcGlyph))
    assert arc.rgba == pytest.approx(single[0].rgba)  # same couple, same colour
    looks = hand_styles()
    by_tail = sorted((g.tail_m[1], g) for g in glyphs if isinstance(g, ArrowGlyph))
    assert [g.rgba for _, g in by_tail] == [
        pytest.approx(hex_to_rgba(looks["trail"].control_hex)),
        pytest.approx(hex_to_rgba(looks["lead"].control_hex)),
    ]
    assert [g.tail_m[1] for _, g in by_tail] == [-0.05, 0.05]
    assert len([g for g in glyphs if isinstance(g, ArrowGlyph)]) == 2  # mid force 0
    # the total case adds the equivalent force arrow to the two hand arrows
    total = compare_glyphs(_split(), "total", STYLE, settings, "force")
    assert len([g for g in total if isinstance(g, ArrowGlyph)]) == 3
    assert len([g for g in total if isinstance(g, TorqueArcGlyph)]) == 1
    for g in total:
        if g.label.startswith("grip:"):
            assert g.rgba == pytest.approx(settings.rgba("total"))


def test_compare_sums_the_same_wrench_the_per_hand_arrows_show() -> None:
    """The midhands force arrow equals the vector sum of the drawn per-hand
    forces (parallel-axis bookkeeping stays exact under comparison)."""
    settings = load_midhands_settings()
    glyphs = compare_glyphs(_split(), "total", STYLE, settings, "force")
    drawn = [g for g in glyphs if isinstance(g, ArrowGlyph)]
    hands = [g for g in drawn if not g.label.startswith("grip:")]
    (arrow,) = [g for g in drawn if g.label.startswith("grip:net")]
    summed = np.add.reduce([np.subtract(g.tip_m, g.tail_m) for g in hands], dtype=float)
    np.testing.assert_allclose(np.subtract(arrow.tip_m, arrow.tail_m), summed)


def test_compare_key_has_a_row_for_every_source() -> None:
    settings = load_midhands_settings()
    rows = compare_key("zvcf", settings)
    assert rows == (*hands_colour_key("zvcf", HANDS), *midhands_key("zvcf", settings))
    assert len(rows) == 3
    assert "Lead" in rows[0][0] and "Trail" in rows[1][0]
    assert settings.key_text in rows[2][0]


def test_compare_refuses_an_unknown_case_or_quantity() -> None:
    settings = load_midhands_settings()
    with pytest.raises(ValueError, match="case"):
        compare_glyphs(_split(), "sideways", STYLE, settings, "force")
    with pytest.raises(ValueError, match="quantity"):
        compare_glyphs(_split(), "zvcf", STYLE, settings, "moment")
    with pytest.raises(ValueError, match="quantity"):
        compare_key("zvcf", settings, "moment")


def test_settings_require_the_compare_text(tmp_path) -> None:
    settings = load_midhands_settings()
    assert settings.compare_text
    doc = json.loads(MIDHANDS_SETTINGS_PATH.read_text(encoding="utf-8"))
    without = {k: v for k, v in doc.items() if k != "compare_text"}
    (tmp_path / "cmp.json").write_text(json.dumps(without), encoding="utf-8")
    with pytest.raises(ValueError, match="compare_text"):
        load_midhands_settings(tmp_path / "cmp.json")


def test_the_overlay_compare_feed_draws_both_halves(monkeypatch) -> None:
    from src.shared.python.force_overlay.contracts import ForceTorqueFrame
    from src.tools.native_viewer_export import overlay, ztcf_feed
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed

    monkeypatch.setattr(
        ztcf_feed, "split_glyphs", lambda _swing, draw: lambda _i: draw(_split())
    )
    feed = OverlayFeed(lambda _i: ForceTorqueFrame(0.0, "t", ()))
    opts = overlay.OverlayOptions(ztcf_hands="compare", ztcf_view="zvcf")
    out = overlay._with_ztcf_zvcf(feed, object(), STYLE, opts)
    assert out.colour_key == (
        *hands_colour_key("zvcf", HANDS),
        *midhands_key("zvcf"),
    )
    assert "Lead and trail" in out.extra_legend
    assert "midpoint" in out.extra_legend
    kinds = {type(g) for g in out.extra_arrows(0)}
    assert kinds == {ArrowGlyph, TorqueArcGlyph}
    # the gain lengthens the hand arrows and the couple alike
    gained = overlay.OverlayOptions(
        ztcf_hands="compare", ztcf_view="zvcf", ztcf_arrow_gain=2.0
    )
    big = overlay._with_ztcf_zvcf(feed, object(), STYLE, gained)
    (arc,) = (g for g in big.extra_arrows(0) if isinstance(g, TorqueArcGlyph))
    (plain,) = (g for g in out.extra_arrows(0) if isinstance(g, TorqueArcGlyph))
    assert arc.radius_m == pytest.approx(2 * plain.radius_m)
    assert "2" in big.extra_legend
    with pytest.raises(ValueError, match="midhands"):
        overlay._with_ztcf_zvcf(
            feed,
            object(),
            STYLE,
            overlay.OverlayOptions(ztcf_hands="compare", ztcf_view="tip_to_tail"),
        )


def _split_with_hand_torque() -> HandWrenchSplit:
    """The shared fixture plus a 10 N m ZVCF torque on each hand."""

    def hw(p, f, t):
        return HandWrench(np.array([p]), np.array([f]), np.array([t]))

    lead = {
        "ztcf": hw((0, 0.05, 1), (0, 0, 100.0), (0, 0, 0)),
        "zvcf": hw((0, 0.05, 1), (200.0, 0, 0), (0, 0, 10.0)),
    }
    trail = {
        "ztcf": hw((0, -0.05, 1), (0, 0, 100.0), (0, 0, 0)),
        "zvcf": hw((0, -0.05, 1), (-200.0, 0, 0), (0, 0, 10.0)),
    }
    return HandWrenchSplit({"lead": lead, "trail": trail})


def _hand_arrow_lengths(glyphs: tuple[object, ...]) -> list[float]:
    lengths = []
    for glyph in glyphs:
        if isinstance(glyph, ArrowGlyph) and glyph.label.startswith(("Lead", "Trail")):
            lengths.append(
                float(np.linalg.norm(np.subtract(glyph.tip_m, glyph.tail_m)))
            )
    return lengths


def test_compare_torque_arrows_use_the_same_gain_as_both_hands(monkeypatch) -> None:
    """Compare mode lengthens per-hand torque arrows by ``gain`` once (#16163).

    A second application on the hand style would make compare lengths
    ``gain`` times the both-mode lengths. The couple's own gain stays covered
    by ``test_the_overlay_compare_feed_draws_both_halves``.
    """
    from src.shared.python.force_overlay.contracts import ForceTorqueFrame
    from src.tools.native_viewer_export import overlay, ztcf_feed
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed

    split = _split_with_hand_torque()
    monkeypatch.setattr(
        ztcf_feed, "split_glyphs", lambda _swing, draw: lambda _i: draw(split)
    )
    feed = OverlayFeed(lambda _i: ForceTorqueFrame(0.0, "t", ()))

    def drawn(hands: str, gain: float) -> tuple[object, ...]:
        opts = overlay.OverlayOptions(
            ztcf_hands=hands,
            ztcf_view="zvcf",
            ztcf_quantity="torque",
            ztcf_arrow_gain=gain,
        )
        return overlay._with_ztcf_zvcf(feed, object(), STYLE, opts).extra_arrows(0)

    for gain in (2.0, 4.0):
        assert _hand_arrow_lengths(drawn("compare", gain)) == pytest.approx(
            _hand_arrow_lengths(drawn("both", gain))
        )
    once = _hand_arrow_lengths(drawn("compare", 1.0))
    assert once
    assert _hand_arrow_lengths(drawn("compare", 2.0)) == pytest.approx(
        [2.0 * length for length in once]
    )


def test_midhands_case_setup_is_not_copied_into_both_feeds() -> None:
    """The DRY gate's blocker: one case check, not two copies (#16163)."""
    from scripts.ci.check_dry_duplication_gate import collect_findings

    repo = Path(__file__).resolve().parents[4]
    config = json.loads(
        (repo / "scripts/config/dry_duplication_gate.json").read_text(encoding="utf-8")
    )
    baseline = json.loads((repo / config["baseline_path"]).read_text(encoding="utf-8"))
    quarantine = json.loads(
        (repo / config["quarantine_path"]).read_text(encoding="utf-8")
    )
    overlay = repo / "src/tools/native_viewer_export/overlay.py"
    findings = collect_findings(
        repo_root=repo,
        paths=[overlay],
        config=config,
        baseline=baseline,
        quarantine=quarantine,
    )
    assert findings == [], findings[0].format(repo) if findings else ""
