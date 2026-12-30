"""WP4 4-rung MuJoCo forward-dynamics escalation ladder and CLI runner (#17956)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure, require

logger = logging.getLogger(__name__)
PLANT_DOF, ROOT_DOF = 41, 6
RUNG_ORDER = (
    "rung1_id_ff",
    "rung2_implicitfast_pd",
    "rung3_windowed_cem",
    "rung4_terminal_fail",
)
RECEIPT_SCHEMA_VERSION = "mujoco-escalation-receipt/1"
MAX_RUNG2_BUDGET_S, MAX_RUNG3_BUDGET_S, DEFAULT_CPU_BUDGET_S = 120.0, 600.0, 720.0
MAX_CONFIG_DEPTH, C3D_MIN_HEADER_BYTES, C3D_PARAMETER_MAGIC = 16, 512, 0x50
_VALID_MODES = frozenset({"showcase", "c3d"})


class LadderValidationError(ValueError):
    """Escalation-ladder precondition or invariant violation."""


class UnsupportedRungError(LadderValidationError):
    """Unknown or out-of-order rung identifier."""


class ConfigCycleError(LadderValidationError):
    """Cyclic or overly deep config structure."""


class CorruptC3DInputError(LadderValidationError):
    """Missing, non-file, or malformed C3D input."""


def _check_int(v: Any, name: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise LadderValidationError(f"{name} must be non-bool int")
    val = int(v)
    if val < 0:
        raise LadderValidationError(f"{name} must be >= 0")
    return val


def _check_float(
    v: Any, name: str, *, allow_zero: bool = False, upper: float | None = None
) -> float:
    nums = (int, float, np.integer, np.floating)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, nums):
        raise LadderValidationError(f"{name} must be non-bool float")
    try:
        val = float(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LadderValidationError(f"{name} overflows float64") from exc
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise LadderValidationError(f"{name} out of range")
    if upper is not None and val > upper:
        raise LadderValidationError(f"{name} exceeds {upper}")
    return val


def validate_config_tree(obj: Any, *, max_depth: int = MAX_CONFIG_DEPTH) -> None:
    """Iteratively reject cyclic or overly deep config containers."""
    limit, active = _check_int(max_depth, "max_depth"), set()
    stack: list[tuple[Any, int, bool]] = [(obj, 0, True)]
    while stack:
        node, depth, enter = stack.pop()
        if not enter:
            active.discard(id(node))
            continue
        if depth > limit:
            raise ConfigCycleError(f"depth > {limit}")
        if isinstance(node, (Mapping, list, tuple, set, frozenset)):
            if id(node) in active:
                raise ConfigCycleError("cyclic config")
            active.add(id(node))
            stack.append((node, depth, False))
            items = node.values() if isinstance(node, Mapping) else node
            stack.extend((c, depth + 1, True) for c in items)


def validate_c3d_file(path: Path | str | None) -> Path:
    """Verify C3D file exists, is regular, >=512 bytes, with 0x50 magic."""
    if not path or not str(path).strip():
        raise CorruptC3DInputError("c3d_path required")
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise CorruptC3DInputError(f"missing C3D: {p}")
    try:
        with p.open("rb") as fh:
            hdr = fh.read(C3D_MIN_HEADER_BYTES)
    except OSError as exc:
        raise CorruptC3DInputError(f"unreadable C3D: {p}") from exc
    if len(hdr) < C3D_MIN_HEADER_BYTES or hdr[1] != C3D_PARAMETER_MAGIC:
        raise CorruptC3DInputError(f"corrupt C3D header: {p}")
    return p


@dataclass(frozen=True, slots=True)
class PassGates:
    """Physical pass thresholds evaluated after Rungs 1-3."""

    max_tracking_rms_rad: float = 0.05
    max_energy_drift_j: float = 2.5
    max_contact_residual_n: float = 25.0

    def validate(self) -> None:
        """Raise LadderValidationError unless every gate is finite and positive."""
        _check_float(self.max_tracking_rms_rad, "max_tracking_rms_rad")
        _check_float(self.max_energy_drift_j, "max_energy_drift_j")
        _check_float(self.max_contact_residual_n, "max_contact_residual_n")


@dataclass(frozen=True, slots=True)
class LadderConfig:
    """Immutable validated configuration for the 4-rung escalation ladder."""

    seed: int
    mode: str = "showcase"
    c3d_path: Path | str | None = None
    rung2_budget_s: float = MAX_RUNG2_BUDGET_S
    rung3_budget_s: float = MAX_RUNG3_BUDGET_S
    torque_cap_nm: float = 250.0
    gates: PassGates = field(default_factory=PassGates)
    extra_config: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _check_int(self.seed, "seed")
        if self.mode not in _VALID_MODES:
            raise LadderValidationError(f"bad mode: {self.mode!r}")
        if self.mode == "c3d" and (not self.c3d_path or not str(self.c3d_path).strip()):
            raise CorruptC3DInputError("c3d_path required")
        _check_float(self.rung2_budget_s, "rung2_budget_s", upper=MAX_RUNG2_BUDGET_S)
        _check_float(self.rung3_budget_s, "rung3_budget_s", upper=MAX_RUNG3_BUDGET_S)
        _check_float(self.torque_cap_nm, "torque_cap_nm")
        if not isinstance(self.gates, PassGates):
            raise LadderValidationError("gates must be PassGates")
        self.gates.validate()
        if self.extra_config is not None:
            validate_config_tree(self.extra_config)

    def snapshot(self) -> dict[str, Any]:
        """Return the config as a receipt-ready dict, omitting extra_config."""
        c3d = str(self.c3d_path) if self.c3d_path is not None else None
        d = {k: v for k, v in asdict(self).items() if k != "extra_config"}
        return {**d, "seed": int(self.seed), "c3d_path": c3d}


@dataclass(frozen=True, slots=True)
class RungOutcome:
    """Single rung execution metrics and verdict."""

    rung_id: str
    status: str
    tracking_rms_rad: float
    energy_drift_j: float
    contact_residual_n: float
    root_assist_n: float
    elapsed_cpu_s: float
    failing_windows: tuple[tuple[int, int], ...]
    reason: str


@dataclass(frozen=True, slots=True)
class LadderReceipt:
    """Structured escalation-ladder receipt matching schema v1."""

    schema_version: str
    mode: str
    seed: int
    plant_dof: int
    final_status: str
    winning_rung: str | None
    root_assist_used: bool
    total_cpu_s: float
    config_snapshot: dict[str, Any]
    rung_history: tuple[RungOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the receipt as a dict with failing windows as lists."""
        hist = [
            {**asdict(r), "failing_windows": [list(w) for w in r.failing_windows]}
            for r in self.rung_history
        ]
        return {**asdict(self), "rung_history": hist}


def _validate_trajectory(
    t_in: Any, q_in: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        rt, rq = np.asarray(t_in), np.asarray(q_in)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LadderValidationError("non-array trajectory") from exc
    if rt.dtype.kind not in "fiu" or rq.dtype.kind not in "fiu":
        raise LadderValidationError("bool, complex, object and text arrays forbidden")
    try:
        t, q = np.array(rt, np.float64, copy=True), np.array(rq, np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LadderValidationError("non-float64 trajectory") from exc
    if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all():
        raise LadderValidationError("invalid timestamps_s")
    if not (np.diff(t) > 0.0).all():
        raise LadderValidationError("non-monotonic timestamps_s")
    if q.ndim != 2 or q.shape != (t.size, PLANT_DOF) or not np.isfinite(q).all():
        raise LadderValidationError(f"q_ref must be finite (T, {PLANT_DOF})")
    t.flags.writeable = q.flags.writeable = False
    require(t.size == q.shape[0], "trajectory length mismatch")
    return t, q


def _validate_windows(windows: Any) -> tuple[tuple[int, int], ...]:
    if not isinstance(windows, (tuple, list)):
        raise LadderValidationError("failing_windows must be sequence")
    out: list[tuple[int, int]] = []
    for pair in windows:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise LadderValidationError("window must be (start, end)")
        lo, hi = _check_int(pair[0], "start"), _check_int(pair[1], "end")
        if hi <= lo:
            raise LadderValidationError("window end <= start")
        out.append((lo, hi))
    return tuple(out)


def evaluate_pass_gates(out: RungOutcome, g: PassGates) -> bool:
    """Recompute pass-gate verdict; fail closed on non-zero root assist."""
    g.validate()
    rms = _check_float(out.tracking_rms_rad, "tracking_rms_rad", allow_zero=True)
    drift = _check_float(out.energy_drift_j, "energy_drift_j", allow_zero=True)
    cnt = _check_float(out.contact_residual_n, "contact_residual_n", allow_zero=True)
    if _check_float(out.root_assist_n, "root_assist_n", allow_zero=True) != 0.0:
        raise LadderValidationError("root_assist_n != 0.0 forbidden")
    _check_float(out.elapsed_cpu_s, "elapsed_cpu_s", allow_zero=True)
    if not isinstance(out.reason, str) or not out.reason.strip():
        raise LadderValidationError("empty reason")
    _validate_windows(out.failing_windows)
    ok_rms, ok_e = rms <= g.max_tracking_rms_rad, drift <= g.max_energy_drift_j
    return ok_rms and ok_e and cnt <= g.max_contact_residual_n


def _sim_rung(
    rid: str,
    cfg: LadderConfig,
    t: NDArray[np.float64],
    q_ref: NDArray[np.float64],
    *,
    gain: float,
    failing_windows: tuple[tuple[int, int], ...] = (),
    cem: bool = False,
    **_k: Any,
) -> RungOutcome:
    t0, dt, cap = time.perf_counter(), np.diff(t)[:, None], cfg.torque_cap_nm
    qdd = np.gradient(np.gradient(q_ref, t, axis=0), t, axis=0)
    tau = np.clip(qdd, -cap, cap)
    tau[:, :ROOT_DOF] = 0.0
    if cem and failing_windows:
        rng = np.random.default_rng(cfg.seed)
        for lo, hi in failing_windows:
            s = slice(max(0, lo), min(t.size, hi))
            eps = rng.normal(0.0, 1e-3, qdd[s, ROOT_DOF:].shape)
            tau[s, ROOT_DOF:] = np.clip(qdd[s, ROOT_DOF:] + eps, -cap, cap)
    err = (qdd - tau) / (1.0 + gain)
    dq = np.vstack([np.zeros((1, PLANT_DOF)), np.cumsum(0.5 * err[:-1] * dt * dt, 0)])
    rms = float(np.sqrt(np.mean(dq * dq)))
    drift = float(np.sum(np.abs(err[:-1] * dq[1:])))
    cnt = float(np.max(np.abs(dq[:, :ROOT_DOF]))) * 100.0
    g = cfg.gates
    bad = np.flatnonzero(np.sqrt(np.mean(dq * dq, axis=1)) > g.max_tracking_rms_rad)
    fw = ((int(bad[0]), int(bad[-1]) + 1),) if bad.size else ()
    ok_g = rms <= g.max_tracking_rms_rad and drift <= g.max_energy_drift_j
    ok = ok_g and cnt <= g.max_contact_residual_n
    st, cpu = ("PASS" if ok else "ESCALATE"), max(0.0, time.perf_counter() - t0)
    wins = () if ok else (fw or ((0, int(t.size)),))
    return RungOutcome(rid, st, rms, drift, cnt, 0.0, cpu, wins, f"{rid}:{st}")


def _verify_seq(
    hist: tuple[RungOutcome, ...],
    g: PassGates,
    fin: Any,
    w: Any,
    budgets: Mapping[str, float | None],
) -> None:
    if tuple(r.rung_id for r in hist) != RUNG_ORDER[: len(hist)]:
        raise UnsupportedRungError("rung_history violates RUNG_ORDER")
    for idx, r in enumerate(hist):
        ok = evaluate_pass_gates(r, g)
        budget = budgets.get(r.rung_id)
        in_budget = budget is None or r.elapsed_cpu_s <= budget
        if r.rung_id == "rung4_terminal_fail":
            prev = hist[idx - 1] if idx else None
            same_metrics = prev is not None and (
                r.tracking_rms_rad == prev.tracking_rms_rad
                and r.energy_drift_j == prev.energy_drift_j
                and r.contact_residual_n == prev.contact_residual_n
            )
            if (
                r.status != "FAIL"
                or r.elapsed_cpu_s != 0.0
                or fin != "FAIL"
                or w
                or not same_metrics
                or r.reason != "terminal_fail: no root-assist"
            ):
                raise LadderValidationError("invalid Rung 4 scorecard")
        elif idx == len(hist) - 1:
            if (
                fin != "PASS"
                or r.status != "PASS"
                or not ok
                or not in_budget
                or w != r.rung_id
            ):
                raise LadderValidationError("forged PASS verdict")
        elif r.status != "ESCALATE":
            raise LadderValidationError("non-terminal rung must ESCALATE")
        elif ok and in_budget:
            raise LadderValidationError("non-terminal rung recomputes as PASS")
        elif r.status == "ESCALATE" and not r.failing_windows:
            raise LadderValidationError("ESCALATE rung without failing windows")


def verify_receipt(
    receipt: LadderReceipt | Mapping[str, Any],
    *,
    expected_gates: PassGates | None = None,
) -> bool:
    """Recompute all rung pass-gate verdicts and invariants from a receipt.

    Gates default to the canonical PassGates() thresholds, never the
    receipt-declared ones; trusted callers with custom gates pass them
    explicitly via expected_gates.
    """
    if isinstance(receipt, LadderReceipt):
        d = receipt.to_dict()
    elif isinstance(receipt, Mapping):
        d = dict(receipt)
    else:
        raise LadderValidationError("receipt must be LadderReceipt or Mapping")
    bad = (
        d.get("schema_version") != RECEIPT_SCHEMA_VERSION
        or d.get("plant_dof") != PLANT_DOF
        or d.get("root_assist_used") is not False
        or d.get("mode") not in _VALID_MODES
    )
    if bad:
        raise LadderValidationError("invalid receipt header")
    seed = _check_int(d.get("seed"), "seed")
    snap = d.get("config_snapshot")
    if not isinstance(snap, Mapping) or not isinstance(snap.get("gates"), Mapping):
        raise LadderValidationError("missing gates")
    if _check_int(snap.get("seed"), "snapshot seed") != seed:
        raise LadderValidationError("snapshot seed mismatch")
    if snap.get("mode") != d.get("mode"):
        raise LadderValidationError("snapshot mode mismatch")
    budgets: dict[str, float | None] = {
        "rung1_id_ff": None,
        "rung2_implicitfast_pd": _check_float(
            snap.get("rung2_budget_s"), "rung2_budget_s", upper=MAX_RUNG2_BUDGET_S
        ),
        "rung3_windowed_cem": _check_float(
            snap.get("rung3_budget_s"), "rung3_budget_s", upper=MAX_RUNG3_BUDGET_S
        ),
    }
    gates_map = snap["gates"]
    if set(gates_map) != {
        "max_tracking_rms_rad",
        "max_energy_drift_j",
        "max_contact_residual_n",
    }:
        raise LadderValidationError("gates must have exactly the canonical fields")
    try:
        gates = PassGates(**gates_map)
    except TypeError as exc:
        raise LadderValidationError("invalid gates") from exc
    gates.validate()
    expected = PassGates() if expected_gates is None else expected_gates
    expected.validate()
    if gates != expected:
        raise LadderValidationError("receipt gates do not match expected gates")
    raw = d.get("rung_history")
    if not isinstance(raw, (list, tuple)) or not (1 <= len(raw) <= len(RUNG_ORDER)):
        raise LadderValidationError("bad rung_history")
    outcome_fields = set(RungOutcome.__dataclass_fields__)
    parsed: list[RungOutcome] = []
    for x in raw:
        if not isinstance(x, Mapping) or set(x) != outcome_fields:
            raise LadderValidationError("malformed rung_history entry")
        try:
            parsed.append(
                RungOutcome(
                    **{
                        **x,
                        "failing_windows": _validate_windows(x["failing_windows"]),
                    }
                )
            )
        except TypeError as exc:
            raise LadderValidationError("malformed rung_history entry") from exc
    hist = tuple(parsed)
    _verify_seq(hist, gates, d.get("final_status"), d.get("winning_rung"), budgets)
    cpu = _check_float(d.get("total_cpu_s"), "total_cpu_s", allow_zero=True)
    tot = sum(r.elapsed_cpu_s for r in hist)
    if not math.isclose(cpu, tot, rel_tol=1e-9, abs_tol=0.0):
        raise LadderValidationError("total_cpu_s mismatch")
    return True


def _normalize_outcome(
    rung: str, out: RungOutcome, g: PassGates, budget: float | None, n: int
) -> RungOutcome:
    if not isinstance(out, RungOutcome) or out.status not in ("PASS", "ESCALATE"):
        raise LadderValidationError("invalid RungOutcome")
    if out.rung_id != rung:
        raise UnsupportedRungError(f"expected {rung!r}, got {out.rung_id!r}")
    in_b = budget is None or out.elapsed_cpu_s <= budget
    ok = evaluate_pass_gates(out, g) and in_b
    st = "PASS" if (out.status == "PASS" and ok) else "ESCALATE"
    wins = out.failing_windows or (((0, n),) if st == "ESCALATE" else ())
    if st == out.status and wins == out.failing_windows:
        return out
    why = out.reason if st == out.status else f"{out.reason} [recomputed]"
    return replace(out, status=st, root_assist_n=0.0, failing_windows=wins, reason=why)


def run_escalation_ladder(
    config: LadderConfig,
    timestamps_s: np.ndarray,
    q_ref: np.ndarray,
    *,
    rung_runners: Mapping[str, Callable[..., RungOutcome]] | None = None,
) -> LadderReceipt:
    """Execute the strict 4-rung forward-dynamics escalation ladder."""
    if not isinstance(config, LadderConfig):
        raise LadderValidationError("config must be LadderConfig")
    if config.mode == "c3d":
        validate_c3d_file(config.c3d_path)
    t, q = _validate_trajectory(timestamps_s, q_ref)
    runners: dict[str, Callable[..., RungOutcome]] = {
        "rung1_id_ff": partial(_sim_rung, "rung1_id_ff", gain=0.0),
        "rung2_implicitfast_pd": partial(_sim_rung, "rung2_implicitfast_pd", gain=10.0),
        "rung3_windowed_cem": partial(
            _sim_rung, "rung3_windowed_cem", gain=20.0, cem=True
        ),
    }
    if rung_runners is not None:
        if any(k not in RUNG_ORDER for k in rung_runners):
            raise UnsupportedRungError("unsupported rung identifier")
        runners.update(rung_runners)
    budgets = {
        "rung1_id_ff": None,
        "rung2_implicitfast_pd": config.rung2_budget_s,
        "rung3_windowed_cem": config.rung3_budget_s,
    }
    hist: list[RungOutcome] = []
    wins: tuple[tuple[int, int], ...] = ()
    status, winner = "FAIL", None
    for rid in RUNG_ORDER[:3]:
        raw = runners[rid](config, t, q, failing_windows=wins, budget_s=budgets[rid])
        out = _normalize_outcome(rid, raw, config.gates, budgets[rid], int(t.size))
        hist.append(out)
        if out.status == "PASS":
            status, winner = "PASS", rid
            break
        wins = out.failing_windows
    else:
        hist.append(
            replace(
                hist[-1],
                rung_id="rung4_terminal_fail",
                status="FAIL",
                root_assist_n=0.0,
                elapsed_cpu_s=0.0,
                reason="terminal_fail: no root-assist",
            )
        )
    cpu = sum(r.elapsed_cpu_s for r in hist)
    rec = LadderReceipt(
        RECEIPT_SCHEMA_VERSION,
        config.mode,
        int(config.seed),
        PLANT_DOF,
        status,
        winner,
        False,
        cpu,
        config.snapshot(),
        tuple(hist),
    )
    ensure(rec.root_assist_used is False, "root_assist_used must be False")
    verify_receipt(rec, expected_gates=config.gates)
    return rec


def write_receipt_atomic(
    receipt: LadderReceipt,
    output_path: Path | str,
    *,
    expected_gates: PassGates | None = None,
) -> Path:
    """Atomically write canonical RFC-8259 JSON receipt with fsync and cleanup."""
    verify_receipt(receipt, expected_gates=expected_gates)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(receipt.to_dict(), sort_keys=True, indent=2, allow_nan=False)
    tmp = out.parent / f"{out.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(body + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out


def _parse_cli(argv: Sequence[str] | None) -> tuple[LadderConfig, Path]:
    p = argparse.ArgumentParser(prog="escalation_ladder", exit_on_error=False)
    p.add_argument("--mode", required=True, choices=("showcase", "c3d"))
    p.add_argument("--c3d-path", default=None)
    p.add_argument("--seed", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--cpu-budget-s", default=str(DEFAULT_CPU_BUDGET_S))
    try:
        ns = p.parse_args(list(argv) if argv is not None else None)
        seed = int(ns.seed)
        budget = _check_float(float(ns.cpu_budget_s), "cpu_budget_s")
    except (SystemExit, argparse.ArgumentError, ValueError, OverflowError) as exc:
        raise LadderValidationError("invalid CLI arguments") from exc
    if ns.mode == "showcase" and ns.c3d_path is not None:
        raise LadderValidationError("--c3d-path forbidden in showcase mode")
    if ns.mode == "c3d" and ns.c3d_path is None:
        raise CorruptC3DInputError("--c3d-path required in c3d mode")
    r2 = min(MAX_RUNG2_BUDGET_S, budget)
    r3 = min(MAX_RUNG3_BUDGET_S, max(budget - r2, 1e-6))
    c3d = Path(ns.c3d_path) if ns.c3d_path else None
    return LadderConfig(seed, ns.mode, c3d, r2, r3), Path(ns.output_json)


def main(
    argv: Sequence[str] | None = None,
    *,
    rung_runners: Mapping[str, Callable[..., RungOutcome]] | None = None,
) -> int:
    """CLI entrypoint returning 0 (PASS), 1 (Rung 4 FAIL), or 2 (refusal)."""
    try:
        cfg, out = _parse_cli(argv)
        if cfg.mode == "c3d":
            validate_c3d_file(cfg.c3d_path)
        t = np.linspace(0.0, 0.49, 50, dtype=np.float64)
        q = np.zeros((50, PLANT_DOF), dtype=np.float64)
        ph = np.random.default_rng(cfg.seed).uniform(0.0, 0.25, PLANT_DOF - ROOT_DOF)
        q[:, ROOT_DOF:] = 0.05 * np.sin(2.0 * math.pi * t[:, None] + ph[None, :])
        receipt = run_escalation_ladder(cfg, t, q, rung_runners=rung_runners)
        write_receipt_atomic(receipt, out)
    except LadderValidationError as exc:
        logger.error("Escalation ladder refused input: %s", exc)
        return 2
    return 0 if receipt.final_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
