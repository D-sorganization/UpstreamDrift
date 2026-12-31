"""Headless constraint-qualification receipt tests for issue #15329."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.model_appearance.hand_backends import (
    joint_angles,
    metacarpal_arch,
    qa,
    skinned_human,
    skinned_settings,
    skinning,
    trail_hand_qualification as thq,
    trigger_finger,
    wrist_blend_gate as wbg,
)

pytestmark = pytest.mark.unit
_SR, _QR = skinned_settings.load_settings_mapping(), qa.load_hand_visual_quality()
_CFG = thq.load_qualification_config()
_ASSET = skinned_human._sized_assets(0.19, 0.085, skinned_settings.default_settings())
_EDGE_M, _RAD_M, _rep = 0.010, 0.028, dataclasses.replace


def _arch() -> thq.ArchObs:
    rays = {"ring": (13.0, 7.0), "little": (26.0, 13.0)}
    t_rays = {
        r: {"flexion_deg": f, "ulnar_deviation_deg": u} for r, (f, u) in rays.items()
    }
    raw = copy.deepcopy(_SR)
    raw["metacarpal_arch"] = {**raw["metacarpal_arch"], "trail": t_rays}
    asset = _ASSET[0]
    hand = skinned_human._GripHand(asset, skinned_settings.settings_from_mapping(raw))
    metacarpal_arch.set_metacarpal_arch(hand, "trail")
    f_ang = {f"{f}_prox": math.radians(70.0) for f in joint_angles.FINGERS}
    ang = {**skinned_human._straight_angles(), **f_ang}
    w = hand.transforms(ang)
    b0 = skinned_human._GripHand(asset, skinned_settings.default_settings())
    base, posed = (skinning.pose_vertices(asset, m) for m in (b0.transforms(ang), w))
    es = metacarpal_arch.edge_stretch(base, posed, asset.faces)
    pm = np.zeros(len(asset.rest_vertices), dtype=bool)
    pm[asset.dominant_vertex_ids(_CFG.palm_bones)] = True
    tw, ps = 0.0, es[pm[asset.faces].all(axis=1)]
    for r in rays:
        i = asset.bone_index(f"meta_{r}")
        d = asset.bone_tails[i] - asset.bone_heads[i]
        rv = Rotation.from_matrix(w[i][:3, :3]).as_rotvec()
        tw = max(tw, float(abs(rv @ (d / np.linalg.norm(d)))))
    flips = int(skinning.flipped_face_count(asset, w, posed))
    eb, pb = (float(es.min()), float(es.max())), (float(ps.min()), float(ps.max()))
    src = str(_SR["metacarpal_arch"]["_source"])
    return thq.ArchObs(src, (), tuple(rays), tuple(rays.items()), tw, flips, eb, pb)


def _trigger() -> thq.TriggerObs:
    hist, closed = [], math.radians(-10.0)
    side = {"index_prox": closed}
    curl = SimpleNamespace(step_rad=math.radians(2.0), contact_tolerance_m=0.001)
    ld_deg, tr_deg = _CFG.trigger_spread_deg
    st = SimpleNamespace(
        side_close_trigger_spread_deg=(("lead", ld_deg), ("trail", tr_deg)),
        side_close_trigger_back_off_deg=_CFG.back_off_deg,
        curl=curl,
    )
    p = SimpleNamespace(
        settings=st,
        side=side,
        swing_sideways=lambda b, sw=0.0: side.__setitem__(b, sw) if b else None,
        joint_position=lambda b, _: (
            np.zeros(3)
            if b == "middle_dist"
            else np.array([0.02 + 0.05 * math.sin(side["index_prox"]), 0.0, 0.0])
        ),
        segment_ids=lambda _: np.array([1]),
        points=lambda a: np.array([[0.0, 0.0, 0.0], [float(a["lift"]), 0.0, 0.0]]),
    )

    def _wrap() -> dict[str, float]:
        s = abs(math.degrees(side["index_prox"] - closed))
        hist.append(s)
        return {"spread": s, "lift": 0.0005 * max(s - 20.0, 0.0)}

    b0 = side["index_prox"]
    trigger_finger.spread_trigger_finger(p, {}, "lead")
    ld = abs(math.degrees(side["index_prox"] - b0))
    w = trigger_finger.wrap_trigger_finger(
        p, "trail", {"closed": 0.0}, lambda pts: pts[:, 0], _wrap
    )
    return thq.TriggerObs(
        ld, float(w["spread"]), 0.015, float(w["lift"]), 0.001, 0.005, 95.0, tuple(hist)
    )


def _cuff(bend: float, step: float = 0.0006) -> wbg.CuffStepMetric:
    th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    c, s, z, t = np.cos(th), np.sin(th), np.zeros_like(th), np.deg2rad(6.0)
    rd = _RAD_M + step
    return wbg.measure_cuff_surface_step(
        proximal_ring_m=np.column_stack([z, _RAD_M * c, _RAD_M * s]),
        distal_ring_m=np.column_stack([z + _EDGE_M, rd * c, rd * s]),
        proximal_normals=np.column_stack([z, c, s]),
        distal_normals=np.column_stack([z + np.sin(t), np.cos(t) * c, np.cos(t) * s]),
        rest_edge_length_m=_EDGE_M,
        wrist_bend_deg=bend,
    )


def _wrist() -> thq.WristObs:
    g = _CFG.wrist_gate
    sw = tuple(wbg.SwingPhaseMarginSample(p, 7.0, 7.0, 16.0) for p in g.swing_phases)
    cm = tuple(_cuff(b) for b in g.wrist_bend_sweep_deg)
    return thq.WristObs(str(_QR["owner_trail_seat"]), 0.020, cm, sw, 20.0)


def test_declared_and_valid_receipt() -> None:
    assert all(r.passed for r in thq.validate_declared_constraints(_CFG))
    assert thq.REQUIRED_DOI in _CFG.arch_source
    a, tr, w = _arch(), _trigger(), _wrist()
    r = thq.evaluate_qualification(_CFG, arch=a, trigger=tr, wrist=w)
    assert r.passed and not r.failed_checks
    declared = (
        "config.source_doi",
        "config.arch_empty",
        "config.trigger_defaults",
        "config.default_seat",
        "config.wrist_sweep",
        "config.wrist_blend_zero",
    )
    assert tuple(c.name for c in r.checks[: len(declared)]) == declared
    assert "eight_view_visual_score_gte_7" in r.unverified_gates
    assert '"trail-hand-qualification-v1"' in json.dumps(r.to_dict())


def test_negatives_matrix() -> None:
    a, tr, w = _arch(), _trigger(), _wrist()
    cm, sw = w.cuff_metrics, w.swing_samples
    sw0 = (_rep(sw[0], trail_elbow_flexion_deg=1.0), *sw[1:])
    cases = (
        (_rep(a, source_citation="none"), tr, w, "arch.source_citation"),
        (_rep(a, lead_active_rays=("ring",)), tr, w, "arch.lead_untouched"),
        (_rep(a, max_axial_twist_rad=1e-3), tr, w, "arch.zero_twist"),
        (_rep(a, flipped_faces=1), tr, w, "arch.no_flips"),
        (_rep(a, edge_stretch=(0.8, 4.0)), tr, w, "arch.edge_stretch"),
        (_rep(a, palm_stretch=(0.5, 1.2)), tr, w, "arch.palm_stretch"),
        (_rep(a, ray_angles_deg=(("ring", (0.0, -2.0)),)), tr, w, "arch.limits"),
        (_rep(a, ray_angles_deg=(("little", (26.0, 0.0)),)), tr, w, "arch.limits"),
        (a, _rep(tr, lead_spread_deg=1.0), w, "trigger.lead_zero"),
        (a, _rep(tr, trail_spread_deg=0.0), w, "trigger.trail_band"),
        (a, _rep(tr, trail_spread_deg=45.0), w, "trigger.trail_band"),
        (a, _rep(tr, index_middle_gap_m=0.004), w, "trigger.gap"),
        (a, _rep(tr, index_middle_gap_m=0.030), w, "trigger.gap"),
        (a, _rep(tr, tip_gap_m=0.002), w, "trigger.tip_contact"),
        (a, _rep(tr, thumb_past_m=0.020), w, "trigger.thumb_past"),
        (a, _rep(tr, azimuth_deg=30.0), w, "trigger.azimuth"),
        (a, _rep(tr, back_off_deg=(30.0, 30.0)), w, "trigger.back_off"),
        (a, _rep(tr, back_off_deg=(30.0, 10.0)), w, "trigger.back_off"),
        (a, tr, _rep(w, default_seat="covered_square"), "wrist.default_seat"),
        (a, tr, _rep(w, extension_deg=15.0), "wrist.extension"),
        (a, tr, _rep(w, cuff_metrics=cm[:-1]), "wrist.cuff_sweep"),
        (a, tr, _rep(w, cuff_metrics=(_cuff(20.0, 0.004), *cm[1:])), "wrist.cuff_20"),
        (a, tr, _rep(w, swing_samples=sw[:-1]), "wrist.swing_margins"),
        (a, tr, _rep(w, swing_samples=sw0), "wrist.swing_margins"),
    )
    for ba, bt, bw, exp in cases:
        r = thq.evaluate_qualification(_CFG, arch=ba, trigger=bt, wrist=bw)
        assert not r.passed and exp in r.failed_checks, exp


def test_declared_constraints_rejected() -> None:
    a, tr, w = _arch(), _trigger(), _wrist()
    set_arch = _rep(
        _CFG.arch,
        hands=(
            ("lead", ()),
            ("trail", (("ring", (10.0, 5.0)),)),
        ),
    )
    one_bend = _rep(_CFG.wrist_gate, wrist_bend_sweep_deg=(20.0,))
    cases = (
        (
            _rep(_CFG, arch_source="https://example.org/no-doi"),
            a,
            tr,
            w,
            "config.source_doi",
        ),
        (_rep(_CFG, arch=set_arch), a, tr, w, "config.arch_empty"),
        (
            _rep(_CFG, trigger_spread_deg=(1.0, _CFG.trigger_spread_deg[1])),
            a,
            tr,
            w,
            "config.trigger_defaults",
        ),
        (_rep(_CFG, default_seat="covered_square"), a, tr, w, "config.default_seat"),
        (
            _rep(_CFG, wrist_gate=one_bend),
            a,
            tr,
            _rep(w, cuff_metrics=(_cuff(20.0),)),
            "config.wrist_sweep",
        ),
        (_rep(_CFG, default_blend_m=0.010), a, tr, w, "config.wrist_blend_zero"),
        (_CFG, _rep(a, trail_active_rays=("thumb",)), tr, w, "arch.ray_names"),
    )
    for cfg, ba, bt, bw, exp in cases:
        r = thq.evaluate_qualification(cfg, arch=ba, trigger=bt, wrist=bw)
        assert not r.passed and exp in r.failed_checks, exp
        assert {exp} == set(r.failed_checks), (exp, r.failed_checks)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, np.True_, "1.0"])
def test_unusable_and_missing_rejected(bad: object) -> None:
    for fn in (
        lambda: _rep(_arch(), max_axial_twist_rad=bad),  # type: ignore[arg-type]
        lambda: _rep(_trigger(), index_middle_gap_m=bad),  # type: ignore[arg-type]
        lambda: _rep(_wrist(), blend_m=bad),  # type: ignore[arg-type]
    ):
        with pytest.raises((TypeError, ValueError)):
            fn()
    with pytest.raises(TypeError):
        thq.evaluate_qualification(_CFG, arch=_arch(), trigger=None, wrist=_wrist())  # type: ignore[arg-type]
    bq = copy.deepcopy(_QR)
    bq["trigger_index_side_gap_m"] = [0.004, 0.024]
    with pytest.raises(ValueError, match="trigger_index_side_gap_m"):
        thq.QualificationConfig.from_configs(_SR, bq)


@pytest.mark.parametrize(
    "active",
    [("ring",), ("index", "little"), ("ring", "little", "ring")],
)
def test_active_rays_must_match_the_measured_arch(active: tuple[str, ...]) -> None:
    arch = _rep(_arch(), trail_active_rays=active)
    receipt = thq.evaluate_qualification(
        _CFG, arch=arch, trigger=_trigger(), wrist=_wrist()
    )
    assert not receipt.passed
    assert receipt.failed_checks == ("arch.ray_names",)


def test_repeated_angle_records_cannot_overwrite_a_measurement() -> None:
    arch = _arch()
    angles = (("ring", (0.0, 0.0)), *arch.ray_angles_deg)
    receipt = thq.evaluate_qualification(
        _CFG, arch=_rep(arch, ray_angles_deg=angles), trigger=_trigger(), wrist=_wrist()
    )
    assert not receipt.passed
    assert receipt.failed_checks == ("arch.ray_names",)


def test_stationary_rays_and_measurement_order_do_not_change_the_active_set() -> None:
    arch = _arch()
    angles = (("index", (0.0, 0.0)), *reversed(arch.ray_angles_deg))
    receipt = thq.evaluate_qualification(
        _CFG, arch=_rep(arch, ray_angles_deg=angles), trigger=_trigger(), wrist=_wrist()
    )
    assert receipt.passed


@pytest.mark.parametrize("offset", [-0.01, 0.01])
def test_reported_trigger_spread_must_match_the_last_wrap(offset: float) -> None:
    trigger = _trigger()
    reported = trigger.back_off_deg[-1] + offset
    receipt = thq.evaluate_qualification(
        _CFG,
        arch=_arch(),
        trigger=_rep(trigger, trail_spread_deg=reported),
        wrist=_wrist(),
    )
    assert not receipt.passed
    assert receipt.failed_checks == ("trigger.back_off",)


def test_single_wrap_allows_roundoff_in_the_retained_spread() -> None:
    spread = _CFG.trigger_spread_deg[1]
    trigger = _rep(_trigger(), back_off_deg=(spread,), trail_spread_deg=spread - 1e-8)
    assert thq.evaluate_qualification(
        _CFG, arch=_arch(), trigger=trigger, wrist=_wrist()
    ).passed
