"""Constrained loads from a real MuJoCo chain under synthetic motion (#17876)."""

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    ValidityStatus,
)

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]
SEEDS = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/evidence/ground_support/anthro_driver_seeds"
)


@pytest.fixture(scope="module")
def chain():
    return _motion(-1.0)


def _motion(acceleration):
    pytest.importorskip("mujoco")
    pytest.importorskip("clarabel")
    from src.shared.python.motion_matching.club_shaft_chain import passive_coordinates
    from src.shared.python.motion_matching.execution.spec_builder import (
        with_shaft_model,
    )
    from src.shared.python.motion_matching.multi_engine_torque_allocator import (
        MujocoForceAdapter,
    )
    from src.shared.python.motion_matching.passive_response import passive_response

    base = json.loads((SEEDS / "full_body_spec_hipcal_scaled.json").read_bytes())
    spec = with_shaft_model(base, "driver", "chain")
    blob = json.dumps(spec).encode()
    adapter = MujocoForceAdapter(blob)
    with np.load(SEEDS / "dynamics_record.npz") as record:
        address = dict(zip(base["coordinate_order"], record["q"][0], strict=True))
    shaft = passive_coordinates(spec)
    address.update(dict.fromkeys(shaft, 0.0))
    order = list(adapter.coordinate_order)
    times = np.arange(4) * 0.001
    q = np.tile([address[n] for n in order], (len(times), 1))
    v, a = np.zeros_like(q), np.zeros_like(q)
    # Uniform horizontal acceleration in the lab. The shaft equilibrates in
    # the accelerating frame, so its mass contributes to both force components.
    q[:, 0] += acceleration * times**2 / 2
    v[:, 0], a[:, 0] = acceleration * times, acceleration
    passive_response(adapter, times, q, v, a, 0.0001)
    data = json.loads(
        Path(__file__).with_name("fixtures").joinpath("variation_v1.json").read_bytes()
    )
    data.update(validity="dynamically_consistent", achieved_chs_mph=0.01)
    for s, t, row in zip(data["samples"], times, q, strict=True):
        pose = dict(zip(order, row, strict=True))
        s.update(
            time_s=t,
            body_q=[pose[n] for n in base["coordinate_order"]],
            shaft_q=[pose[n] for n in shaft],
        )
    return (
        SwingVariationBundle.model_validate_json(json.dumps(data)),
        blob,
        v,
        a,
        spec["club"]["total_mass_kg"],
        adapter,
        q,
    )


def test_constrained_loads_balance_accelerating_golfer_and_bare_club(chain):
    from src.shared.python.swing_comparison.variation_loads import with_inverse_dynamics

    from src.shared.python.swing_comparison.variation import AllocatedLoads

    source, blob, v, a, mass, adapter, q = chain
    result = with_inverse_dynamics(source, blob, v, a)
    assert result.validity is ValidityStatus.MODEL_DEPENDENT
    assert result.source == "fixture" and result.spec_hash == source.spec_hash
    assert source.samples[0].loads is None
    assert (
        SwingVariationBundle.model_validate_json(result.to_canonical_json()) == result
    )
    for i, sample in enumerate(result.samples):
        loads = sample.loads
        assert isinstance(loads, AllocatedLoads)
        assert loads.sharing_model == "minimum_effort_coulomb_v1"
        assert loads.validity == "model_dependent"
        assert len(loads.joint_torques_nm) == len(adapter.actuated_indices)
        assert sample.shaft_q == source.samples[i].shaft_q
        ground = np.add(loads.left_grf_n, loads.right_grf_n)
        rhs = adapter.compute_inverse_dynamics(q[i], v[i], a[i])
        np.testing.assert_allclose(ground, rhs[:3], atol=1e-6)
        assert min(loads.left_grf_n[2], loads.right_grf_n[2]) > 0
        net = np.add(loads.left_wrench[:3], loads.right_wrench[:3])
        np.testing.assert_allclose(net, mass * np.array([-1, 0, 9.80665]), atol=1e-6)


@pytest.mark.parametrize("invalid", ["badge", "model", "partial", "mixed"])
def test_split_requires_attribution_on_every_frame(chain, invalid):
    from src.shared.python.swing_comparison.variation_loads import with_inverse_dynamics

    data = json.loads(with_inverse_dynamics(*chain[:4]).to_canonical_json())
    loads = data["samples"][1]["loads"]
    if invalid == "badge":
        data["validity"] = "dynamically_consistent"
    elif invalid == "mixed":
        data["samples"][1]["loads"] = {"joint_torques_nm": loads["joint_torques_nm"]}
    else:
        del loads["sharing_model" if invalid == "model" else "left_grf_n"]
    with pytest.raises(ValidationError):
        SwingVariationBundle.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("fault", ["airborne", "shaft", "grip"])
def test_failed_frame_discards_all_loads_and_shaft_states(chain, fault):
    from src.shared.python.swing_comparison.variation_loads import with_inverse_dynamics

    bundle, blob, v, a, _, adapter, _ = chain
    data = bundle.model_dump(mode="json")
    acc = a.copy()
    if fault == "airborne":
        data["samples"][-1]["body_q"][2] += 1
    else:
        name = "shaft_bend_x_0" if fault == "shaft" else "RWInputX"
        acc[-1, list(adapter.coordinate_order).index(name)] += 100
    result = with_inverse_dynamics(
        SwingVariationBundle.model_validate_json(json.dumps(data)), blob, v, acc
    )
    assert result.validity is ValidityStatus.SOLVER_FAILED
    assert result.failure_reason and "frame 3" in result.failure_reason
    assert not result.samples and result.achieved_chs_mph is None
    assert result.top_index is result.impact_index is None
    assert (
        SwingVariationBundle.model_validate_json(result.to_canonical_json()) == result
    )


@pytest.mark.parametrize("bad", ["preview", "shape", "nan"])
def test_malformed_inputs_are_contract_errors(chain, bad):
    from src.shared.python.swing_comparison.variation_loads import with_inverse_dynamics

    bundle, blob, v, a = chain[:4]
    if bad == "preview":
        bundle = SwingVariationBundle.model_validate_json(
            (Path(__file__).parent / "fixtures/variation_v1.json").read_bytes()
        )
    elif bad == "shape":
        v = v[:-1]
    else:
        v = v * np.nan
    with pytest.raises(ValueError):
        with_inverse_dynamics(bundle, blob, v, a)


def test_forward_acceleration_outside_support_cannot_invent_root_force():
    motion = _motion(1.0)
    from src.shared.python.swing_comparison.variation_loads import with_inverse_dynamics

    result = with_inverse_dynamics(*motion[:4])
    assert result.validity is ValidityStatus.SOLVER_FAILED
    assert result.failure_reason == "frame 0: force balance"


@pytest.mark.parametrize("fault", ["measured", "overwrite", "foreign_contact"])
def test_refuse_misattributed_or_overwritten_loads(chain, fault):
    from src.shared.python.swing_comparison.variation_loads import with_inverse_dynamics

    bundle, blob, v, a = chain[:4]
    if fault == "measured":
        bundle = bundle.model_copy(update={"source": "measured"})
    elif fault == "overwrite":
        bundle = with_inverse_dynamics(bundle, blob, v, a)
    else:
        spec = json.loads(blob)
        spec["contact"]["spheres"][0]["name"] = "elbow_l"
        blob = json.dumps(spec).encode()
    with pytest.raises(ValueError, match="solver|foot"):
        with_inverse_dynamics(bundle, blob, v, a)
