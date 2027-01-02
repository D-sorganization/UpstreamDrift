"""Engine exporter: same-input bundle NPZ to SwingLab results package JSON (#18540)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.motion_capture.swinglab_viewer import results_package as rp


def _bundle_channels(bundle: Any) -> list[dict[str, Any]]:
    q, v, tau = bundle.reference_q, bundle.reference_v, bundle.efforts
    specs = (
        ("joint_angle", "Fitted coordinate", q, None),
        ("joint_velocity", "Fitted rate", v, None),
        ("joint_torque", "Allocation torque", tau, "N m"),
        ("joint_power", "Torque times velocity", tau * v[:-1], "W"),
    )
    return [
        {
            "name": f"{qty}.{coord}",
            "quantity": qty,
            "definition": f"{words} for {coord}"
            + ("" if unit else "; unit not stated in the bundle"),
            "provenance": "model-fit",
            "values": arr[:, index].tolist() + ([None] if unit else []),
            "unit": unit,
        }
        for index, coord in enumerate(bundle.coordinate_order)
        for qty, words, arr, unit in specs
    ]


def export_from_bundle(
    bundle_path: Path,
    output_path: Path,
    *,
    engine_version: str | None,
    model_id: str | None,
    model_version: str | None,
    coupling: str | None = None,
    rate_hz: float | None = None,
    extra_channels: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Extend a ``same-input-bundle/v1`` NPZ into a new results package JSON.

    Torque and power are ``null`` at the final state (no effort sample);
    ``extra_channels`` carries engine series such as GRF, ZTCF and ZVCF.
    """
    from src.shared.python.motion_matching.same_input import InputBundle

    path = Path(bundle_path)
    b = InputBundle.load(path)
    model = {"id": model_id, "version": model_version}
    model.update(coupling=coupling, sha256=b.spec_sha256)
    engine = {"name": b.reference_engine, "version": engine_version}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rate = rate_hz if rate_hz is not None else 1.0 / b.dt_s
    pkg = rp.export_results_package(
        frames=b.steps + 1,
        rate_hz=rate,
        channels=[*_bundle_channels(b), *extra_channels],
        engine=engine,
        model=model,
        inputs=[{"name": path.name, "sha256": digest}],
    )
    with Path(output_path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(pkg, allow_nan=False, separators=(",", ":")))
    return pkg
