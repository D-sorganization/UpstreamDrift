"""Thermal profile predictor router.  See issue #608."""

from __future__ import annotations  # noqa: E402, F404

import math  # noqa: E402

from fastapi import APIRouter, HTTPException  # noqa: E402

from src.shared.python.sidekick.process_calculators.constants import (  # noqa: E402
    CELSIUS_TO_KELVIN_OFFSET,
)

from ..contracts.thermal_profile import (  # noqa: E402
    ThermalProfileDataPoint,
    ThermalProfileRequest,
    ThermalProfileResponse,
)

router = APIRouter(prefix="/api/calc/thermal-profile", tags=["thermal-profile"])

#: Power profiles ``power_func`` implements; anything else is rejected.
POWER_PROFILES: frozenset[str] = frozenset({"constant", "linear_ramp", "step"})
#: Absolute zero in degrees Celsius.
ABSOLUTE_ZERO_C: float = -CELSIUS_TO_KELVIN_OFFSET


def _require_physical_inputs(request: ThermalProfileRequest) -> None:
    """Fail closed on temperatures below absolute zero or an unknown profile."""
    for name in ("initial_temp_c", "ambient_temp_c"):
        value: float = getattr(request, name)
        if value < ABSOLUTE_ZERO_C:
            raise ValueError(
                f"{name}={value} is below absolute zero ({ABSOLUTE_ZERO_C} C)"
            )
    if request.power_profile not in POWER_PROFILES:
        raise ValueError(
            f"power_profile={request.power_profile!r} is not one of "
            f"{sorted(POWER_PROFILES)}"
        )


@router.post("", response_model=ThermalProfileResponse)
def predict_thermal_profile(
    request: ThermalProfileRequest,
) -> ThermalProfileResponse:
    """Predict temperature profile for a heated vessel."""
    try:
        result = _solve_thermal_profile(request)
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


def _solve_thermal_profile(
    request: ThermalProfileRequest,
) -> ThermalProfileResponse:
    """Solve the thermal ODE using RK4 integration."""
    _require_physical_inputs(request)
    # Build power function.  The pydantic contract declares these fields
    # float/str, but the changed-file mypy lane runs --follow-imports=skip, so
    # the contract module resolves to Any from here; bind annotated locals to
    # keep the numeric types visible.
    power_w: float = request.power_w
    profile: str = request.power_profile
    ramp_rate_w_per_s: float = request.ramp_rate_w_per_s
    step_time_s: float = request.step_time_s

    def power_func(t: float) -> float:
        # ``profile`` was checked against POWER_PROFILES above.
        if profile == "linear_ramp":
            return power_w + ramp_rate_w_per_s * t
        if profile == "step":
            return power_w if t < step_time_s else 0.0
        return power_w

    # ODE: dT/dt = (Q_in - h*(T - T_amb)) / C_th
    thermal_mass: float = request.thermal_mass_j_per_k
    h: float = request.heat_loss_coeff_w_per_k
    t_amb: float = request.ambient_temp_c

    def deriv(t: float, temp: float) -> float:
        if t is None:
            raise ValueError("t must be provided")
        q_in = power_func(t)
        q_loss = h * (temp - t_amb)
        return (q_in - q_loss) / thermal_mass

    # RK4 integration
    dt: float = (request.t_end_s - request.t_start_s) / (request.num_points - 1)
    data: list[ThermalProfileDataPoint] = []
    temp: float = request.initial_temp_c

    for i in range(request.num_points):
        t = request.t_start_s + i * dt
        q = power_func(t)
        q_loss = h * (temp - t_amb)
        if not all(math.isfinite(value) for value in (t, temp, q, q_loss)):
            raise ValueError(
                "Thermal profile diverged with non-finite values; reduce the "
                "time span or check the thermal inputs"
            )

        data.append(
            ThermalProfileDataPoint(
                time_s=round(t, 4),
                temperature_c=round(temp, 4),
                power_w=round(q, 4),
                heat_loss_w=round(q_loss, 4),
            )
        )

        if i < request.num_points - 1:
            k1 = deriv(t, temp)
            k2 = deriv(t + dt / 2, temp + dt * k1 / 2)
            k3 = deriv(t + dt / 2, temp + dt * k2 / 2)
            k4 = deriv(t + dt, temp + dt * k3)
            temp += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if not math.isfinite(temp):
                raise ValueError(
                    "Thermal profile diverged with non-finite values; reduce the "
                    "time span or check the thermal inputs"
                )

    temps = [d.temperature_c for d in data]
    final_temp = temps[-1]
    max_temp = max(temps)
    min_temp = min(temps)

    steady_state = None
    time_constant = None
    if profile == "constant" and h > 0:
        steady_state = round(power_w / h + t_amb, 4)
        time_constant = round(thermal_mass / h, 4)

    return ThermalProfileResponse(
        data=data,
        final_temp_c=round(final_temp, 4),
        max_temp_c=round(max_temp, 4),
        min_temp_c=round(min_temp, 4),
        temp_change_c=round(final_temp - request.initial_temp_c, 4),
        steady_state_temp_c=steady_state,
        time_constant_s=time_constant,
    )
