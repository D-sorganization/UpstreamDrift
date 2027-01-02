"""``ud-sim ball-flight-spin-view``: headless spin-axis view receipt (#18320).

Thin adapter over :mod:`src.shared.python.physics.ball_flight_spin_view`; the
same core and versioned payload back the REST route, the MCP tool, the PyQt
Shot Tracer and the React ball-flight screen (#18328). The physics package is
imported inside the command so building the ``ud-sim`` parser stays light.
"""

from __future__ import annotations

import argparse
import json
import sys


def add_ball_flight_command(subparsers: argparse._SubParsersAction) -> None:
    """Register ``ball-flight-spin-view`` on the ``ud-sim`` parser."""
    parser = subparsers.add_parser(
        "ball-flight-spin-view",
        help="Print the ball-flight spin-axis readout and illustrative impact frame",
        description=(
            "Emit the versioned spin-axis view payload (readout, projected ball "
            "frame, illustrative impact frame and contract) from the shared "
            "headless core. Exit codes: 0 printed; 2 invalid input."
        ),
    )
    parser.add_argument("--spin-rate-rpm", type=float, default=2600.0)
    parser.add_argument("--spin-axis-tilt-deg", type=float, default=0.0)
    parser.add_argument("--drawn-lateral-deviation-m", type=float, default=None)
    parser.add_argument("--spin-angle-rad", type=float, default=0.0)
    parser.add_argument(
        "--cycle-pos",
        type=float,
        default=None,
        help="Illustrative impact cycle position; wraps to [0, 1)",
    )
    parser.add_argument(
        "--slowdown-factor",
        type=float,
        default=None,
        help="On-screen spin slowdown factor",
    )


def ball_flight_spin_view_command(args: argparse.Namespace) -> int:
    """Run ``ball-flight-spin-view``: print JSON; 0 printed, 2 invalid input."""
    from src.shared.python.physics.ball_flight_spin_view import (
        SPIN_SLOWDOWN_FACTOR,
        STATIC_IMPACT_POS,
        spin_view,
    )

    try:
        payload = spin_view(
            args.spin_rate_rpm,
            args.spin_axis_tilt_deg,
            args.drawn_lateral_deviation_m,
            spin_angle_rad=args.spin_angle_rad,
            cycle_pos=(STATIC_IMPACT_POS if args.cycle_pos is None else args.cycle_pos),
            slowdown_factor=(
                SPIN_SLOWDOWN_FACTOR
                if args.slowdown_factor is None
                else args.slowdown_factor
            ),
        )
    except ValueError as exc:
        sys.stderr.write(f"ud-sim ball-flight-spin-view error: {exc}\n")
        return 2
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0
