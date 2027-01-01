/**
 * BallSpinImpactPanel — rendered SVG spin-axis alignment and readout (#18320).
 *
 * Finding from review: the drawn axis line was mirrored vertically relative
 * to the rotating dimples. The tip must land on the same ray as the projected
 * spin pole.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { BallSpinImpactPanel } from "./BallSpinImpactPanel";
import {
  projectBallPoints,
  type ImpactContract,
  type SpinReadout,
} from "@/pages/ballFlightModel";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const CONTRACT: ImpactContract = {
  illustrative: true,
  cycle_s: 2.6,
  static_pos: 0.41,
  approach_end: 0.32,
  contact_end: 0.5,
  launch_end: 0.92,
  compression_fraction: 0.28,
  phase_labels: {
    approach: "Approach",
    contact: "Contact — ball compressed",
    launch: "Launch",
    settle: "Reset",
  },
};

function readoutAt(tiltDeg: number): SpinReadout {
  const rad = (tiltDeg * Math.PI) / 180;
  return {
    schema_version: "1.0.0",
    spin_rate_rpm: 2600,
    axis_tilt_deg: tiltDeg,
    spin_axis_unit: [0, -Math.cos(rad), Math.sin(rad)],
    display_rev_per_sec: 2600 / 60 / 60,
    display_period_s: 3600 / 2600,
    slowdown_factor: 60,
    curve_direction: tiltDeg > 0 ? "left" : "right",
    curve_label: tiltDeg > 0 ? "Draw / hook — curves left" : "Fade / slice — curves right",
  };
}

function stubReducedMotion() {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    configurable: true,
    value: vi.fn().mockReturnValue({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }),
  });
}

const CX = 120;
const CY = 104;
const SPIN_R = 64;

function screenUnit(x: number, y: number): [number, number] {
  const length = Math.hypot(x - CX, y - CY);
  return [(x - CX) / length, (y - CY) / length];
}

describe("BallSpinImpactPanel spin-axis alignment (#18320)", () => {
  it.each([45, -45, 20, -20])(
    "draws the spin-axis line tip on the projected spin pole at %d° tilt",
    (tiltDeg) => {
      stubReducedMotion();
      const readout = readoutAt(tiltDeg);
      const { container } = render(
        <BallSpinImpactPanel readout={readout} impactContract={CONTRACT} />,
      );
      const pole = projectBallPoints(
        [readout.spin_axis_unit],
        readout.spin_axis_unit,
        0,
      )[0];
      const expected = screenUnit(CX + pole.x * SPIN_R, CY - pole.y * SPIN_R);
      const line = container.querySelector('line[stroke="#fbbf24"]') as SVGLineElement;
      const tip = container.querySelector('circle[fill="#fbbf24"]') as SVGCircleElement;
      expect(line).not.toBeNull();
      expect(tip).not.toBeNull();
      const lineTipX = Number(line.getAttribute("x2"));
      const lineTipY = Number(line.getAttribute("y2"));
      const dotX = Number(tip.getAttribute("cx"));
      const dotY = Number(tip.getAttribute("cy"));
      expect(lineTipX).toBeCloseTo(dotX, 10);
      expect(lineTipY).toBeCloseTo(dotY, 10);
      const actual = screenUnit(dotX, dotY);
      expect(actual[0]).toBeCloseTo(expected[0], 10);
      expect(actual[1]).toBeCloseTo(expected[1], 10);
    },
  );

  it("renders the API readout and illustrative phase label", () => {
    stubReducedMotion();
    render(<BallSpinImpactPanel readout={readoutAt(12)} impactContract={CONTRACT} />);
    expect(screen.getByTestId("spin-rate-readout")).toHaveTextContent("2,600 RPM");
    expect(screen.getByTestId("spin-axis-tilt-readout")).toHaveTextContent("+12.0°");
    expect(screen.getByTestId("curve-direction-readout")).toHaveTextContent(
      "Draw / hook — curves left",
    );
    expect(screen.getByTestId("compression-illustrative-badge")).toHaveTextContent(
      "Illustrative",
    );
    expect(screen.getByTestId("impact-phase-label")).toHaveTextContent(
      "Phase: Contact — ball compressed",
    );
  });
});
