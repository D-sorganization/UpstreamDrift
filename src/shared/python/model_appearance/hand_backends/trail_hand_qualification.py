"""Headless constraint-qualification checker and receipt for issue #15329.

Composes metacarpal-arch, trigger-finger, and blended-wrist contracts against
existing hand configs and observations; fails closed under python and python -O.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.shared.python.model_appearance.hand_backends import (
    joint_angles,
    metacarpal_arch,
    qa,
    skinned_settings,
)
from src.shared.python.model_appearance.hand_backends import wrist_blend_gate as wbg

RECEIPT_SCHEMA, ISSUE_NUMBER = "trail-hand-qualification-v1", 15329
REQUIRED_DOI, DEFAULT_SEAT = "10.1053/jhsu.2001.28761", "palm_on_thumb"
MAX_TWIST_RAD, _TOL = 1e-9, 1e-6
UNVERIFIED_GATES: tuple[str, ...] = (
    "eight_view_visual_score_gte_7",
    "real_cuff_surface_extraction",
    "swing_pose_refit_margins",
)


def _num(name: str, v: object, lo: float | None = None, gt: bool = False) -> float:
    real = (int, float, np.integer, np.floating)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, real):
        raise TypeError(f"{name}: expected real number")
    out = float(v)
    if not math.isfinite(out) or (lo is not None and (out <= lo if gt else out < lo)):
        raise ValueError(f"{name}: invalid ({out})")
    return out


def _band(name: str, raw: object) -> tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name}: expected pair")
    lo, hi = _num(f"{name}[0]", raw[0]), _num(f"{name}[1]", raw[1])
    if lo > hi:
        raise ValueError(f"{name}: inverted band")
    return (lo, hi)


def _str(name: str, v: object) -> str:
    if not isinstance(v, str) or not v:
        raise TypeError(f"{name}: expected non-empty str")
    return v


def _gate(name: str, fn: Callable[[], object]) -> tuple[str, bool, str]:
    try:
        fn()
        return (name, True, "ok")
    except ValueError as exc:
        return (name, False, str(exc))


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class QualificationConfig:
    arch: metacarpal_arch.MetacarpalArchSettings
    arch_source: str
    stretch: tuple[tuple[float, float], tuple[float, float]]
    palm_bones: tuple[str, ...]
    trigger_spread_deg: tuple[float, float]
    back_off_deg: float
    max_index_gap_m: float
    trigger_gap_m: tuple[float, float]
    max_thumb_past_m: float
    azimuth_deg: tuple[float, float]
    default_seat: str
    default_blend_m: float
    min_wrist_ext_deg: float
    wrist_gate: wbg.WristBlendGateConfig

    def __post_init__(self) -> None:
        if self.trigger_gap_m[0] <= self.max_index_gap_m:
            raise ValueError("trigger_index_side_gap_m[0] <= max_index_gap_m")
        if not (0.0 <= self.azimuth_deg[0] <= self.azimuth_deg[1] <= 180.0):
            raise ValueError("trail_index_joint_azimuth_deg outside [0, 180]")

    @classmethod
    def from_configs(
        cls, s: Mapping[str, Any], q: Mapping[str, Any]
    ) -> QualificationConfig:
        """Build the qualification config from hand and quality mappings.

        Preconditions: ``s`` is the skinned-hand settings mapping and ``q``
        the hand visual-quality mapping, both fully populated.
        Postcondition: the returned config satisfies every field contract.
        """
        ar, sc, sp = (
            s["metacarpal_arch"],
            s["side_close"],
            s["side_close"]["trigger_spread_deg"],
        )
        ask, tw, mm = (
            q["metacarpal_arch_skin"],
            s["wrist"]["trail"],
            q["trail_grip"]["measured_most"],
        )
        return cls(
            metacarpal_arch.MetacarpalArchSettings.from_mapping(ar),
            _str("_source", ar["_source"]),
            (
                _band("edge", ask["edge_stretch_range"]),
                _band("palm", ask["palm_edge_stretch_range"]),
            ),
            tuple(_str("palm_bones", b) for b in ask["palm_bones"]),
            (_num("lead", sp["lead"], 0.0), _num("trail", sp["trail"], 0.0)),
            _num("back_off", sc["trigger_back_off_deg"], 0.0, True),
            _num("max_idx_gap", q["max_index_side_gap_m"], 0.0, True),
            _band("trigger_index_side_gap_m", q["trigger_index_side_gap_m"]),
            _num("thumb_past", q["max_trail_thumb_past_index_joint_m"], 0.0, True),
            _band("azimuth", q["trail_index_joint_azimuth_deg"]),
            _str("seat", q["owner_trail_seat"]),
            _num("blend", tw.get("blend_half_width_m", 0.0), 0.0),
            _num("ext", mm["least_wrist_extension_deg"], 0.0),
            wbg.WristBlendGateConfig.from_mapping(q["blended_wrist_gate_15329"]),
        )


def load_qualification_config() -> QualificationConfig:
    """Load the shipped hand configs into a qualification config.

    Postcondition: ``arch_source`` cites the shipped declarative source.
    """
    return QualificationConfig.from_configs(
        skinned_settings.load_settings_mapping(), qa.load_hand_visual_quality()
    )


@dataclass(frozen=True)
class ArchObs:
    source_citation: str
    lead_active_rays: tuple[str, ...]
    trail_active_rays: tuple[str, ...]
    ray_angles_deg: tuple[tuple[str, tuple[float, float]], ...]
    max_axial_twist_rad: float
    flipped_faces: int
    edge_stretch: tuple[float, float]
    palm_stretch: tuple[float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.source_citation, str):
            raise TypeError("source_citation: expected str")
        _num("max_axial_twist_rad", self.max_axial_twist_rad, 0.0)
        ff = self.flipped_faces
        bad = isinstance(ff, (bool, np.bool_)) or not isinstance(ff, (int, np.integer))
        if bad or int(ff) < 0:
            raise (TypeError if bad else ValueError)("flipped_faces: invalid")
        for k in ("edge_stretch", "palm_stretch"):
            if min(_band(k, getattr(self, k))) <= 0.0:
                raise ValueError(f"{k}: must be positive")
        for ray, ang in self.ray_angles_deg:
            _str("ray", ray)
            if len(ang) != 2:
                raise ValueError(f"{ray}: expected 2 angles")
            _num(f"{ray}.flex", ang[0]), _num(f"{ray}.ulnar", ang[1])


@dataclass(frozen=True)
class TriggerObs:
    lead_spread_deg: float
    trail_spread_deg: float
    index_middle_gap_m: float
    tip_gap_m: float
    tip_tol_m: float
    thumb_past_m: float
    azimuth_deg: float
    back_off_deg: tuple[float, ...]

    def __post_init__(self) -> None:
        for k in ("lead_spread_deg", "trail_spread_deg", "index_middle_gap_m"):
            _num(k, getattr(self, k), 0.0)
        _num("tip_gap_m", self.tip_gap_m, 0.0)
        _num("tip_tol_m", self.tip_tol_m, 0.0, True)
        _num("thumb_past_m", self.thumb_past_m), _num("azimuth_deg", self.azimuth_deg)
        for i, s in enumerate(self.back_off_deg):
            _num(f"back_off_deg[{i}]", s, 0.0)


@dataclass(frozen=True)
class WristObs:
    default_seat: str
    blend_m: float
    cuff_metrics: tuple[wbg.CuffStepMetric, ...]
    swing_samples: tuple[wbg.SwingPhaseMarginSample, ...]
    extension_deg: float

    def __post_init__(self) -> None:
        _str("default_seat", self.default_seat)
        _num("blend_m", self.blend_m, 0.0), _num("extension_deg", self.extension_deg)


@dataclass(frozen=True)
class QualificationReceipt:
    schema_version: str
    issue: int
    passed: bool
    checks: tuple[CheckResult, ...]
    failed_checks: tuple[str, ...]
    unverified_gates: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the receipt."""
        return asdict(self)


def validate_declared_constraints(cfg: QualificationConfig) -> tuple[CheckResult, ...]:
    """Check the declared constraints of ``cfg`` against their contracts.

    Postcondition: one ``CheckResult`` per declared constraint, in a fixed
    order, with ``passed`` false for every violated contract.
    """
    ar, sw, (l0, t0) = (
        cfg.arch,
        cfg.wrist_gate.wrist_bend_sweep_deg,
        cfg.trigger_spread_deg,
    )
    return tuple(
        CheckResult(n, bool(ok), d)
        for n, ok, d in (
            ("config.source_doi", REQUIRED_DOI in cfg.arch_source, REQUIRED_DOI),
            ("config.arch_empty", not ar.of("lead") and not ar.of("trail"), "empty"),
            ("config.trigger_defaults", l0 == 0 and t0 > 0, f"{l0}/{t0}"),
            ("config.default_seat", cfg.default_seat == DEFAULT_SEAT, cfg.default_seat),
            ("config.wrist_sweep", min(sw) >= 20.0 and max(sw) > 20.0, f"{sw}"),
            ("config.wrist_blend_zero", cfg.default_blend_m == 0.0, "0.0"),
        )
    )


def _ray_names_match(arch: ArchObs) -> bool:
    """Each measured ray occurs once and only moving rays are active."""
    active = set(arch.trail_active_rays)
    measured = dict(arch.ray_angles_deg)
    return (
        len(active) == len(arch.trail_active_rays)
        and len(measured) == len(arch.ray_angles_deg)
        and active.issubset(joint_angles.FINGERS)
        and active == {ray for ray, angles in measured.items() if any(angles)}
    )


def _back_off_ok(trigger: TriggerObs, max_deg: float, step: float) -> bool:
    """The final wrap must be the spread retained by the trigger finger."""
    bs = trigger.back_off_deg
    if (
        not bs
        or bs[0] > max_deg + _TOL
        or abs(bs[-1] - trigger.trail_spread_deg) > _TOL
    ):
        return False
    return all(
        (d := p - c) > 0 and (abs(d - step) <= _TOL or (c == 0 and d < step))
        for p, c in zip(bs, bs[1:], strict=False)
    )


def _eval_checks(
    cfg: QualificationConfig, a: ArchObs, t: TriggerObs, w: WristObs
) -> list[CheckResult]:
    ar, gt, (_, td) = cfg.arch, cfg.wrist_gate, cfg.trigger_spread_deg
    (lo, hi), (plo, phi) = cfg.stretch
    (glo, ghi), (alo, ahi) = cfg.trigger_gap_m, cfg.azimuth_deg
    es, ps, tw = a.edge_stretch, a.palm_stretch, a.max_axial_twist_rad
    g, bo = t.index_middle_gap_m, _back_off_ok(t, td, cfg.back_off_deg)
    sw, hands = (
        sorted(m.wrist_bend_deg for m in w.cuff_metrics),
        (
            ("lead", ()),
            ("trail", a.ray_angles_deg),
        ),
    )
    cls_arch = metacarpal_arch.MetacarpalArchSettings
    rows: list[tuple[str, bool, str]] = [
        ("arch.source_citation", REQUIRED_DOI in a.source_citation, REQUIRED_DOI),
        ("arch.lead_untouched", a.lead_active_rays == (), "empty"),
        (
            "arch.ray_names",
            _ray_names_match(a),
            f"active={a.trail_active_rays}, angles={a.ray_angles_deg}",
        ),
        _gate("arch.limits", lambda: cls_arch(ar.limits_deg, ar.max_step_deg, hands)),
        ("arch.zero_twist", tw <= MAX_TWIST_RAD, f"{tw:.2e}"),
        ("arch.no_flips", a.flipped_faces == 0, f"{a.flipped_faces}"),
        ("arch.edge_stretch", lo <= es[0] and es[1] <= hi, f"{es}"),
        ("arch.palm_stretch", plo <= ps[0] and ps[1] <= phi, f"{ps}"),
        ("trigger.lead_zero", t.lead_spread_deg == 0.0, "0.0"),
        ("trigger.trail_band", 0 < t.trail_spread_deg <= td, "ok"),
        ("trigger.gap", glo < g <= ghi, f"{g:.4f}"),
        ("trigger.tip_contact", t.tip_gap_m <= t.tip_tol_m, f"{t.tip_gap_m:.4f}"),
        ("trigger.thumb_past", t.thumb_past_m <= cfg.max_thumb_past_m, "ok"),
        ("trigger.azimuth", alo <= t.azimuth_deg <= ahi, f"{t.azimuth_deg:.2f}"),
        (
            "trigger.back_off",
            bo,
            f"attempts={t.back_off_deg}, retained={t.trail_spread_deg}",
        ),
        ("wrist.default_seat", w.default_seat == DEFAULT_SEAT, w.default_seat),
        ("wrist.extension", w.extension_deg >= cfg.min_wrist_ext_deg, "ok"),
        ("wrist.cuff_sweep", sw == sorted(gt.wrist_bend_sweep_deg), f"{sw}"),
    ]
    for m in w.cuff_metrics:
        try:
            wbg.verify_cuff_surface_step(m, gt)
            rows.append((f"wrist.cuff_{m.wrist_bend_deg:g}", True, "ok"))
        except ValueError as exc:
            rows.append((f"wrist.cuff_{m.wrist_bend_deg:g}", False, str(exc)))
    sw_fn = wbg.verify_blended_wrist_swing_margins
    rows.append(_gate("wrist.swing_margins", lambda: sw_fn(w.swing_samples, gt)))
    return [CheckResult(n, bool(ok), d) for n, ok, d in rows]


def evaluate_qualification(
    cfg: QualificationConfig, *, arch: ArchObs, trigger: TriggerObs, wrist: WristObs
) -> QualificationReceipt:
    """Evaluate all three #15329 constraint families; fail closed on bad inputs."""
    spec = (
        (cfg, QualificationConfig),
        (arch, ArchObs),
        (trigger, TriggerObs),
        (wrist, WristObs),
    )
    for obj, cls in spec:
        if not isinstance(obj, cls):
            raise TypeError(f"expected {cls.__name__}")
    checks = (
        *validate_declared_constraints(cfg),
        *_eval_checks(cfg, arch, trigger, wrist),
    )
    failed = tuple(c.name for c in checks if not c.passed)
    return QualificationReceipt(
        RECEIPT_SCHEMA, ISSUE_NUMBER, not failed, checks, failed, UNVERIFIED_GATES
    )
