//! # upstream-physics — UpstreamDrift Physics Kernels
//!
//! Provides high-performance, native Rust physics calculations
//! for the UpstreamDrift simulation platform.
//!
//! ## Modules
//!
//! - `rk4`: Generic RK4 numerical integrator with adaptive step control
//! - `contact`: Impact dynamics and ground reaction forces
//! - `swing_plane`: Swing plane fitting and analysis
//!
//! ## Design Principles
//!
//! - **TDD**: Tests written before implementation
//! - **DbC**: Public precondition validation runs in release and debug builds
//! - **DRY**: Consumes `tools-core` for math primitives

pub mod aero_engine;
pub mod aerodynamics;
pub mod ball_flight;
pub mod contact;
pub mod fsp;
pub mod rk4;
pub mod shaft_fem;
pub mod swing_plane;
pub mod wind;

// Re-export primary types from tools-core for convenience.
pub use tools_core::Vector3;

// ── Python bindings (feature-gated) ──────────────────────────────────────────

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Simulate a ball trajectory from Python.
///
/// Returns a `BallTrajectoryResult` with all trajectory points.
///
/// # Arguments
/// - `pos0`: `[x, y, z]` initial position [m]
/// - `vel0`: `[vx, vy, vz]` initial velocity [m/s]
/// - `spin_axis`: unit vector for spin axis direction
/// - `omega0`: initial spin rate [rad/s]
/// - `gravity`: gravity vector (e.g. `[0, 0, -9.81]`)
/// - `wind`: wind velocity [m/s]
/// - `ball`: `AeroBallProperties` instance
/// - `air`: `AirProperties` instance
/// - `config`: `IntegratorConfig` instance
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (pos0, vel0, spin_axis, omega0, gravity, wind, ball, air, config, *, record_integrated_forces=false))]
#[allow(clippy::too_many_arguments)]
fn simulate_ball_trajectory_py(
    pos0: [f64; 3],
    vel0: [f64; 3],
    spin_axis: [f64; 3],
    omega0: f64,
    gravity: [f64; 3],
    wind: [f64; 3],
    ball: aerodynamics::AeroBallProperties,
    air: aerodynamics::AirProperties,
    config: rk4::IntegratorConfig,
    record_integrated_forces: bool,
) -> PyResult<ball_flight::BallTrajectoryResult> {
    ball_flight::simulate_ball_trajectory(
        pos0,
        vel0,
        spin_axis,
        omega0,
        gravity,
        wind,
        &ball,
        &air,
        &config,
        record_integrated_forces,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Calculate post-impact ball state from Python (velocity components + contact params).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (vx, vy, vz, spin_rate, params))]
fn calculate_impact_py(
    vx: f64,
    vy: f64,
    vz: f64,
    spin_rate: f64,
    params: contact::ContactParameters,
) -> PyResult<contact::ContactResult> {
    let velocity = Vector3::new(vx, vy, vz);
    contact::calculate_impact(&velocity, spin_rate, &params)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Clamp a value to `[min_val, max_val]` from Python (delegates to tools-core).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "clamp")]
fn clamp_py(value: f64, min_val: f64, max_val: f64) -> f64 {
    tools_core::clamp(value, min_val, max_val)
}

/// Linear interpolation from Python (delegates to tools-core).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "lerp")]
fn lerp_py(a: f64, b: f64, t: f64) -> f64 {
    tools_core::lerp(a, b, t)
}

/// Physics revision of this kernel, exported to Python as `PHYSICS_REVISION`.
///
/// Bump this whenever kernel physics changes (the release version is locked
/// to the project version, so it cannot flag stale wheels).  Python's
/// `rust_kernel.MIN_PHYSICS_REVISION` must be raised to match.
/// 2: spin-dependent drag (#15460).
/// 3: drag crisis refitted to Choi et al. 2006 (#15443).
#[cfg(feature = "python")]
const PHYSICS_REVISION: u32 = 3;

#[cfg(feature = "python")]
#[pymodule]
fn upstream_physics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PHYSICS_REVISION", PHYSICS_REVISION)?;

    // RK4 Integrator
    m.add_class::<rk4::IntegratorConfig>()?;
    m.add_class::<rk4::IntegrationResult>()?;

    // Contact model
    m.add_class::<contact::ContactParameters>()?;
    m.add_class::<contact::ContactResult>()?;
    m.add_function(pyo3::wrap_pyfunction!(calculate_impact_py, m)?)?;

    // Swing plane (legacy least-squares fitter)
    m.add_class::<swing_plane::SwingPlaneResult>()?;

    // FSP - SVD-based Functional Swing Plane (issue #5502)
    m.add_class::<fsp::Plane>()?;
    m.add_function(pyo3::wrap_pyfunction!(fsp::python::calculate_fsp, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(fsp::python::fsp_slope_deg, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(fsp::python::fsp_direction_deg, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        fsp::python::point_to_fsp_distance,
        m
    )?)?;

    // Aerodynamics
    m.add_class::<aerodynamics::AirProperties>()?;
    m.add_class::<aerodynamics::AeroBallProperties>()?;
    m.add_class::<aerodynamics::AeroForces>()?;

    // Wind & engine orchestrator (Aerodynamics Rust Kernel — issue #5265).
    m.add_class::<wind::WindConfig>()?;
    m.add_class::<wind::WindModel>()?;
    m.add_class::<aero_engine::AeroEngineConfig>()?;
    m.add_class::<aero_engine::AerodynamicsEngine>()?;

    // Ball flight trajectory simulation (wires aerodynamics + RK4)
    m.add_class::<ball_flight::TrajectoryPoint>()?;
    m.add_class::<ball_flight::IntegratedStepForces>()?;
    m.add_class::<ball_flight::BallTrajectoryResult>()?;
    m.add_function(pyo3::wrap_pyfunction!(simulate_ball_trajectory_py, m)?)?;

    // Math utilities shared with tools-core
    m.add_function(pyo3::wrap_pyfunction!(clamp_py, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(lerp_py, m)?)?;

    Ok(())
}

// ── WASM bindings (feature-gated) ────────────────────────────────────────────

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;

/// Create a default IntegratorConfig for browser-side physics (WASM).
#[cfg(feature = "wasm")]
#[wasm_bindgen(js_name = "createIntegratorConfig")]
pub fn create_integrator_config(dt: f64, max_steps: u32) -> Result<JsValue, JsValue> {
    let config = rk4::IntegratorConfig {
        dt,
        max_steps: max_steps as usize,
    };
    config.validate().map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&config)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize IntegratorConfig: {e}")))
}

/// Create default ContactParameters for browser-side physics (WASM).
#[cfg(feature = "wasm")]
#[wasm_bindgen(js_name = "createContactParameters")]
pub fn create_contact_parameters(cor: f64, friction: f64) -> Result<JsValue, JsValue> {
    let params = contact::ContactParameters {
        cor,
        friction,
        ..Default::default()
    };
    params.validate().map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&params)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize ContactParameters: {e}")))
}

/// Compute aerodynamic forces for browser-side physics (WASM).
#[cfg(feature = "wasm")]
#[wasm_bindgen(js_name = "computeAeroForces")]
pub fn wasm_compute_aero_forces(
    vx: f64,
    vy: f64,
    vz: f64,
    sx: f64,
    sy: f64,
    sz: f64,
    air_density: f64,
) -> Result<JsValue, JsValue> {
    let velocity = Vector3::new(vx, vy, vz);
    let spin = Vector3::new(sx, sy, sz);
    if ![vx, vy, vz, sx, sy, sz]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(JsValue::from_str(
            "velocity and spin components must be finite",
        ));
    }
    let ball = aerodynamics::AeroBallProperties::default();
    let air = aerodynamics::AirProperties {
        density: air_density,
        ..Default::default()
    };
    air.validate().map_err(|e| JsValue::from_str(&e))?;
    let forces = aerodynamics::compute_aero_forces(&velocity, &spin, &ball, &air);
    serde_wasm_bindgen::to_value(&forces)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize AeroForces: {e}")))
}
