/**
 * Tests for the BallFlight (Shot Tracer) page.
 *
 * Covers form validation (unit bounds from the field-metadata registry),
 * flight-model multi-select fed by the models endpoint, and results
 * rendering (metrics table + profile charts) with a mocked API.
 *
 * See issue #7456.
 */

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

// Mock the API layer.
const apiFetchMock = vi.fn();
vi.mock("@/api/fetch", () => ({
  apiFetch: (...args: unknown[]) => apiFetchMock(...args),
}));

// Mock the 3D scene (no WebGL in jsdom).
vi.mock("@/components/visualization/BallFlightScene3D", () => ({
  BallFlightScene3D: ({
    trajectories,
  }: {
    trajectories: { modelKey: string }[];
  }) => (
    <div
      data-testid="ball-flight-scene3d"
      data-trajectory-count={trajectories.length}
    />
  ),
}));

// Mock recharts to avoid layout/canvas work in tests.
vi.mock("recharts", () => ({
  LineChart: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="line-chart-mock">{children}</div>
  ),
  Line: ({ name }: { name?: string }) => (
    <div data-testid="chart-line-mock" data-name={name} />
  ),
  XAxis: () => <div data-testid="xaxis-mock" />,
  YAxis: () => <div data-testid="yaxis-mock" />,
  CartesianGrid: () => <div data-testid="grid-mock" />,
  Tooltip: () => <div data-testid="tooltip-mock" />,
  ResponsiveContainer: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="responsive-container-mock">{children}</div>
  ),
}));

import { BallFlightPage } from "./BallFlight";
import { getFieldMetadata } from "@/ux/fieldMetadata";
import {
  invalidLaunchFields,
  modelColor,
  LAUNCH_FIELD_IDS,
  MODEL_COLORS,
  impactFrameAt,
  projectBallPoints,
  rotateAboutAxis,
  type CurveDirection,
  type ImpactContract,
  type SpinReadout,
} from "./ballFlightModel";
import type {
  BallFlightSimulationResponse,
  FlightModelInfo,
} from "./BallFlight";

const MODELS: FlightModelInfo[] = [
  {
    key: "waterloo_penner",
    name: "Waterloo/Penner",
    description: "Quadratic Cd/Cl model",
    reference: "Penner (2003)",
  },
  {
    key: "nathan",
    name: "Nathan",
    description: "Constant Cd/Cl model with spin decay",
    reference: "Nathan et al. (2018)",
  },
];

function makeResult(key: string, name: string) {
  return {
    model_name: name,
    model_key: key,
    trajectory: [
      { time_s: 0, position_m: [0, 0, 0], velocity_mps: [50, 0, 20] },
      { time_s: 1, position_m: [45, 1.5, 18], velocity_mps: [40, 0.5, 5] },
      { time_s: 2, position_m: [80, 3, 0], velocity_mps: [35, 0.5, -15] },
    ],
    summary: {
      carry_m: 80.4,
      apex_m: 18.2,
      flight_time_s: 2.0,
      landing_angle_deg: 32.1,
      lateral_deviation_m: 3.0,
    },
  };
}

const IMPACT_CONTRACT: ImpactContract = {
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

/** Mirrors the headless core readout the server returns for these inputs. */
function makeSpinReadout(
  spinRateRpm: number,
  axisTiltDeg: number,
  lateralM: number | null,
): SpinReadout {
  let direction: CurveDirection =
    Math.abs(axisTiltDeg) <= 0.05 ? "straight" : axisTiltDeg > 0 ? "left" : "right";
  if (lateralM !== null && Number.isFinite(lateralM)) {
    direction = Math.abs(lateralM) <= 0.05 ? "straight" : lateralM > 0 ? "left" : "right";
  }
  const tiltRad = (axisTiltDeg * Math.PI) / 180;
  const revPerSec = spinRateRpm / 60 / 60;
  return {
    schema_version: "1.0.0",
    spin_rate_rpm: spinRateRpm,
    axis_tilt_deg: axisTiltDeg,
    spin_axis_unit: [0, -Math.cos(tiltRad), Math.sin(tiltRad)],
    display_rev_per_sec: revPerSec,
    display_period_s: revPerSec > 0 ? 1 / revPerSec : null,
    slowdown_factor: 60,
    curve_direction: direction,
    curve_label:
      direction === "left"
        ? "Draw / hook — curves left"
        : direction === "right"
          ? "Fade / slice — curves right"
          : "Straight — pure backspin",
  };
}

const SIMULATE_RESPONSE: BallFlightSimulationResponse = {
  ...makeResult("waterloo_penner", "Waterloo/Penner"),
  results: [
    makeResult("waterloo_penner", "Waterloo/Penner"),
    makeResult("nathan", "Nathan"),
  ],
  spin_readout: makeSpinReadout(2600, 0, 3.0),
  impact_contract: IMPACT_CONTRACT,
};

function mockApi() {
  apiFetchMock.mockImplementation(
    (path: string, options?: { method?: string; body?: string }) => {
      if (path === "/api/tools/ball-flight/models") {
        return Promise.resolve({ models: MODELS });
      }
      if (path === "/api/tools/ball-flight/simulate") {
        const body = options?.body
          ? (JSON.parse(options.body) as Record<string, unknown>)
          : {};
        const readout = makeSpinReadout(
          Number(body.spin_rate_rpm ?? 2600),
          Number(body.spin_axis_tilt_deg ?? 0),
          SIMULATE_RESPONSE.results[0].summary.lateral_deviation_m,
        );
        return Promise.resolve({ ...SIMULATE_RESPONSE, spin_readout: readout });
      }
      return Promise.reject(new Error(`Unexpected path: ${path}`));
    },
  );
}

describe("invalidLaunchFields (unit-bound validation)", () => {
  const validValues = Object.fromEntries(
    LAUNCH_FIELD_IDS.map((id) => [id, "0"]),
  ) as Record<(typeof LAUNCH_FIELD_IDS)[number], string>;

  beforeEach(() => {
    validValues["ball_flight.ball_speed"] = "70";
    validValues["ball_flight.launch_angle"] = "12";
    validValues["ball_flight.azimuth_angle"] = "0";
    validValues["ball_flight.spin_rate"] = "2600";
    validValues["ball_flight.spin_axis_tilt"] = "0";
    validValues["ball_flight.wind_speed"] = "0";
    validValues["ball_flight.wind_direction"] = "0";
  });

  it("accepts in-range defaults", () => {
    expect(invalidLaunchFields(validValues)).toEqual([]);
  });

  it.each([
    ["ball_flight.ball_speed", "150"], // > 100 m/s
    ["ball_flight.ball_speed", "0"], // below minimum
    ["ball_flight.launch_angle", "95"], // > 80 deg
    ["ball_flight.spin_rate", "-100"], // negative RPM
    ["ball_flight.spin_rate", "20000"], // > 15000 RPM
    ["ball_flight.wind_speed", "45"], // > 40 m/s
    ["ball_flight.wind_direction", "270"], // > 180 deg
  ] as const)("flags %s = %s as out of range", (fieldId, value) => {
    const values = { ...validValues, [fieldId]: value };
    expect(invalidLaunchFields(values)).toContain(fieldId);
  });

  it("flags non-numeric and empty values", () => {
    expect(
      invalidLaunchFields({ ...validValues, "ball_flight.ball_speed": "abc" }),
    ).toContain("ball_flight.ball_speed");
    expect(
      invalidLaunchFields({ ...validValues, "ball_flight.spin_rate": "" }),
    ).toContain("ball_flight.spin_rate");
  });
});

describe("modelColor", () => {
  it("cycles through the palette", () => {
    expect(modelColor(0)).toBe(MODEL_COLORS[0]);
    expect(modelColor(MODEL_COLORS.length)).toBe(MODEL_COLORS[0]);
  });
});

describe("BallFlightPage", () => {
  beforeEach(() => {
    apiFetchMock.mockReset();
    mockApi();
  });

  it("renders explicit units on every launch-condition field", async () => {
    render(<BallFlightPage />);

    // Units come from the shared field-metadata registry (issue #7246
    // made explicit unit labels mandatory).
    expect(screen.getByText("Ball speed (m/s)")).toBeInTheDocument();
    expect(screen.getByText("Launch angle (deg)")).toBeInTheDocument();
    expect(screen.getByText("Azimuth angle (deg)")).toBeInTheDocument();
    expect(screen.getByText("Spin rate (rpm)")).toBeInTheDocument();
    expect(screen.getByText("Spin-axis tilt (deg)")).toBeInTheDocument();
    expect(screen.getByText("Wind speed (m/s)")).toBeInTheDocument();
    expect(screen.getByText("Wind direction (deg)")).toBeInTheDocument();
  });

  it("loads flight models from the shared registry endpoint", async () => {
    render(<BallFlightPage />);

    await waitFor(() => {
      expect(screen.getByText("Waterloo/Penner")).toBeInTheDocument();
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });
    expect(apiFetchMock).toHaveBeenCalledWith("/api/tools/ball-flight/models");
  });

  it("simulates selected models and renders the per-model metrics table", async () => {
    render(<BallFlightPage />);

    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("simulate-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("metrics-table")).toBeInTheDocument();
    });

    // POST body carries the selected models list.
    const simulateCall = apiFetchMock.mock.calls.find(
      ([path]) => path === "/api/tools/ball-flight/simulate",
    );
    expect(simulateCall).toBeDefined();
    const body = JSON.parse((simulateCall![1] as RequestInit).body as string);
    expect(body.models).toEqual(["waterloo_penner", "nathan"]);
    expect(body.ball_speed_mps).toBe(70);
    expect(body.spin_rate_rpm).toBe(2600);

    // One metrics row per model with carry/apex/time/offline.
    expect(
      screen.getByTestId("metrics-row-waterloo_penner"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("metrics-row-nathan")).toBeInTheDocument();
    expect(screen.getAllByText("80.4")).toHaveLength(2); // carry per model
    expect(screen.getAllByText("18.2")).toHaveLength(2); // apex per model

    // Charts and 3D overlay get one series per model.
    expect(screen.getByTestId("side-profile-chart")).toBeInTheDocument();
    expect(screen.getByTestId("top-profile-chart")).toBeInTheDocument();
    expect(
      screen.getByTestId("ball-flight-scene3d").dataset.trajectoryCount,
    ).toBe("2");
  });

  it("blocks simulate and warns when a value is out of range", async () => {
    render(<BallFlightPage />);

    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });

    const speedInput = screen.getByLabelText(/Ball speed/);
    fireEvent.change(speedInput, { target: { value: "150" } });

    expect(screen.getByTestId("validation-warning")).toHaveTextContent(
      "Ball speed",
    );
    expect(screen.getByTestId("simulate-btn")).toBeDisabled();
  });

  it("disables simulate when no model is selected", async () => {
    render(<BallFlightPage />);

    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });

    // Both models are pre-selected; uncheck them.
    fireEvent.click(screen.getByLabelText("Toggle Waterloo/Penner model"));
    fireEvent.click(screen.getByLabelText("Toggle Nathan model"));

    expect(screen.getByTestId("simulate-btn")).toBeDisabled();
  });

  it("surfaces API errors from simulate", async () => {
    render(<BallFlightPage />);

    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });

    apiFetchMock.mockImplementation((path: string) => {
      if (path === "/api/tools/ball-flight/simulate") {
        return Promise.reject(new Error("boom"));
      }
      return Promise.resolve({ models: MODELS });
    });

    fireEvent.click(screen.getByTestId("simulate-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("error-message")).toHaveTextContent("boom");
    });
  });
});

// =============================================================================
// Import record — ADR-0047 H3 (issue #9352)
// =============================================================================

const IMPORTED_RESULT = {
  model_name: "Nathan",
  model_key: "swing_sim.flight:Nathan",
  model_family: "swing_sim.flight",
  parameter_digest: "a".repeat(64),
  source_id: "swing_sim.flight:Nathan",
  frame_id: "flight_xfwd_yleft_zup",
  trajectory: [
    { time_s: 0, position_m: [0, 0, 0] },
    { time_s: 1, position_m: [45, 1.5, 18] },
    { time_s: 2, position_m: [90, 3, 0] },
  ],
  summary: {
    carry_m: 90.0,
    apex_m: 18.0,
    flight_time_s: 2.0,
    landing_angle_deg: 28.0,
    lateral_deviation_m: 3.0,
  },
};

function jsonFile(content: unknown, name = "trajectory.json"): File {
  return new File([JSON.stringify(content)], name, {
    type: "application/json",
  });
}

describe("BallFlightPage — import record", () => {
  beforeEach(() => {
    apiFetchMock.mockReset();
    mockApi();
  });

  it('renders an "Import record" file input', async () => {
    render(<BallFlightPage />);

    expect(screen.getByLabelText("Import record")).toBeInTheDocument();
    expect(screen.getByTestId("import-file-input")).toBeInTheDocument();
  });

  it("overlays an imported trajectory labeled with model_family/model_name", async () => {
    apiFetchMock.mockImplementation((path: string) => {
      if (path === "/api/tools/ball-flight/models") {
        return Promise.resolve({ models: MODELS });
      }
      if (path === "/api/tools/ball-flight/import") {
        return Promise.resolve(IMPORTED_RESULT);
      }
      return Promise.reject(new Error(`Unexpected path: ${path}`));
    });

    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByTestId("import-file-input")).toBeInTheDocument();
    });

    const file = jsonFile({ format: "swing_sim.ball_flight_trajectory/1" });
    fireEvent.change(screen.getByTestId("import-file-input"), {
      target: { files: [file] },
    });

    await waitFor(() => {
      expect(screen.getByTestId("metrics-table")).toBeInTheDocument();
    });

    // Always labeled with both family and model — never model_name alone.
    // (Rendered twice: once in the metrics table, once in the import list.)
    expect(
      screen.getAllByText("swing_sim.flight / Nathan").length,
    ).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByTestId("metrics-row-swing_sim.flight:Nathan"),
    ).toBeInTheDocument();

    // The API call carried the parsed JSON as `record`.
    const importCall = apiFetchMock.mock.calls.find(
      ([path]) => path === "/api/tools/ball-flight/import",
    );
    expect(importCall).toBeDefined();
    const body = JSON.parse((importCall![1] as RequestInit).body as string);
    expect(body.record).toEqual({
      format: "swing_sim.ball_flight_trajectory/1",
    });

    // The 3D overlay and import list both pick it up.
    expect(
      screen.getByTestId("ball-flight-scene3d").dataset.trajectoryCount,
    ).toBe("1");
    expect(
      screen.getByTestId("import-item-swing_sim.flight:Nathan"),
    ).toBeInTheDocument();
  });

  it("overlays an imported curve alongside computed results", async () => {
    apiFetchMock.mockImplementation((path: string) => {
      if (path === "/api/tools/ball-flight/models") {
        return Promise.resolve({ models: MODELS });
      }
      if (path === "/api/tools/ball-flight/simulate") {
        return Promise.resolve(SIMULATE_RESPONSE);
      }
      if (path === "/api/tools/ball-flight/import") {
        return Promise.resolve(IMPORTED_RESULT);
      }
      return Promise.reject(new Error(`Unexpected path: ${path}`));
    });

    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("simulate-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("metrics-table")).toBeInTheDocument();
    });
    expect(screen.getAllByTestId(/^metrics-row-/)).toHaveLength(2);

    const file = jsonFile({ format: "swing_sim.ball_flight_trajectory/1" });
    fireEvent.change(screen.getByTestId("import-file-input"), {
      target: { files: [file] },
    });

    await waitFor(() => {
      expect(screen.getAllByTestId(/^metrics-row-/)).toHaveLength(3);
    });
    // Computed rows survive untouched alongside the import.
    expect(
      screen.getByTestId("metrics-row-waterloo_penner"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("metrics-row-nathan")).toBeInTheDocument();
    expect(
      screen.getByTestId("metrics-row-swing_sim.flight:Nathan"),
    ).toBeInTheDocument();
  });

  it("shows the API's named refusal reason on a rejected import", async () => {
    apiFetchMock.mockImplementation((path: string) => {
      if (path === "/api/tools/ball-flight/models") {
        return Promise.resolve({ models: MODELS });
      }
      if (path === "/api/tools/ball-flight/import") {
        return Promise.reject(
          new Error(
            "unsupported frame 'app_xtarget_yup_zright': the BallFlight page only plots ['flight_xfwd_yleft_zup']",
          ),
        );
      }
      return Promise.reject(new Error(`Unexpected path: ${path}`));
    });

    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByTestId("import-file-input")).toBeInTheDocument();
    });

    const file = jsonFile({ frame_id: "app_xtarget_yup_zright" });
    fireEvent.change(screen.getByTestId("import-file-input"), {
      target: { files: [file] },
    });

    await waitFor(() => {
      expect(screen.getByTestId("import-error-message")).toHaveTextContent(
        "unsupported frame",
      );
    });
    expect(screen.getByTestId("import-error-message")).toHaveTextContent(
      "app_xtarget_yup_zright",
    );
    // No curve gets added when the import is refused.
    expect(screen.queryByTestId("import-list")).not.toBeInTheDocument();
  });

  it("rejects a non-JSON file client-side without calling the API", async () => {
    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByTestId("import-file-input")).toBeInTheDocument();
    });

    const file = new File(["not json"], "trajectory.json", {
      type: "application/json",
    });
    fireEvent.change(screen.getByTestId("import-file-input"), {
      target: { files: [file] },
    });

    await waitFor(() => {
      expect(screen.getByTestId("import-error-message")).toHaveTextContent(
        "not valid JSON",
      );
    });
    expect(
      apiFetchMock.mock.calls.find(
        ([path]) => path === "/api/tools/ball-flight/import",
      ),
    ).toBeUndefined();
  });

  it("lets an imported curve be removed", async () => {
    apiFetchMock.mockImplementation((path: string) => {
      if (path === "/api/tools/ball-flight/models") {
        return Promise.resolve({ models: MODELS });
      }
      if (path === "/api/tools/ball-flight/import") {
        return Promise.resolve(IMPORTED_RESULT);
      }
      return Promise.reject(new Error(`Unexpected path: ${path}`));
    });

    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByTestId("import-file-input")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByTestId("import-file-input"), {
      target: { files: [jsonFile({})] },
    });
    await waitFor(() => {
      expect(
        screen.getByTestId("import-item-swing_sim.flight:Nathan"),
      ).toBeInTheDocument();
    });

    fireEvent.click(
      screen.getByLabelText("Remove imported curve swing_sim.flight / Nathan"),
    );

    await waitFor(() => {
      expect(screen.queryByTestId("import-list")).not.toBeInTheDocument();
    });
  });

  describe("R10 input snapshot, result provenance, and out-of-order protection (#11150)", () => {
    it("attaches and displays immutable input snapshot on successful simulation", async () => {
      mockApi();
      render(<BallFlightPage />);
      await waitFor(() => {
        expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
      });

      fireEvent.click(screen.getByTestId("simulate-btn"));

      await waitFor(() => {
        expect(screen.getByTestId("result-provenance-banner")).toBeInTheDocument();
      });
      expect(screen.getByTestId("committed-result-badge")).toHaveTextContent(
        "Committed Run",
      );
      expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("70 m/s");
      expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("12°");
      expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("2600 RPM");
      expect(screen.queryByTestId("inputs-changed-indicator")).not.toBeInTheDocument();
    });

    it("displays inputs-modified indicator when user edits inputs after a run", async () => {
      mockApi();
      render(<BallFlightPage />);
      await waitFor(() => {
        expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
      });

      fireEvent.click(screen.getByTestId("simulate-btn"));
      await waitFor(() => {
        expect(screen.getByTestId("result-provenance-banner")).toBeInTheDocument();
      });

      // Edit an input
      fireEvent.change(
        screen.getByLabelText(
          new RegExp(
            getFieldMetadata("ball_flight.ball_speed").label,
            "i",
          ),
        ),
        { target: { value: "75" } },
      );

      await waitFor(() => {
        expect(
          screen.getByTestId("inputs-changed-indicator"),
        ).toBeInTheDocument();
      });
      expect(screen.getByTestId("inputs-changed-indicator")).toHaveTextContent(
        "Inputs modified since this run was calculated",
      );
      // The committed snapshot summary is immutable and still reflects 70 m/s
      expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("70 m/s");
    });

    it("retains and labels prior results as previous result when a subsequent run fails", async () => {
      let callCount = 0;
      apiFetchMock.mockImplementation((path: string) => {
        if (path === "/api/tools/ball-flight/models") {
          return Promise.resolve({ models: MODELS });
        }
        if (path === "/api/tools/ball-flight/simulate") {
          callCount++;
          if (callCount === 1) {
            return Promise.resolve(SIMULATE_RESPONSE);
          }
          return Promise.reject(new Error("Integration step failed"));
        }
        return Promise.reject(new Error(`Unexpected path: ${path}`));
      });

      render(<BallFlightPage />);
      await waitFor(() => {
        expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
      });

      // Run A succeeds
      fireEvent.click(screen.getByTestId("simulate-btn"));
      await waitFor(() => {
        expect(screen.getByTestId("committed-result-badge")).toBeInTheDocument();
      });

      // Edit inputs for Run B
      fireEvent.change(
        screen.getByLabelText(
          new RegExp(
            getFieldMetadata("ball_flight.ball_speed").label,
            "i",
          ),
        ),
        { target: { value: "85" } },
      );

      // Run B fails
      fireEvent.click(screen.getByTestId("simulate-btn"));

      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent(
          "Integration step failed",
        );
      });

      // Result remains visible and explicitly labeled as Previous Result
      expect(screen.getByTestId("previous-result-badge")).toHaveTextContent(
        "Previous Result",
      );
      // Still tied to Run A's inputs (70 m/s), not Run B (85 m/s)
      expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("70 m/s");
      expect(screen.getByTestId("metrics-table")).toBeInTheDocument();
    });

    it("guards against out-of-order responses overwriting newer runs", async () => {
      let resolveFirst!: (val: unknown) => void;
      const firstPromise = new Promise((resolve) => {
        resolveFirst = resolve;
      });

      const responseRun1: BallFlightSimulationResponse = {
        ...makeResult("waterloo_penner", "Run 1 Waterloo"),
        results: [makeResult("waterloo_penner", "Run 1 Waterloo")],
        spin_readout: makeSpinReadout(2600, 0, 3.0),
        impact_contract: IMPACT_CONTRACT,
      };
      const responseRun2: BallFlightSimulationResponse = {
        ...makeResult("waterloo_penner", "Run 2 Waterloo"),
        results: [makeResult("waterloo_penner", "Run 2 Waterloo")],
        spin_readout: makeSpinReadout(2600, 0, 3.0),
        impact_contract: IMPACT_CONTRACT,
      };

      let call = 0;
      apiFetchMock.mockImplementation((path: string) => {
        if (path === "/api/tools/ball-flight/models") {
          return Promise.resolve({ models: MODELS });
        }
        if (path === "/api/tools/ball-flight/simulate") {
          call++;
          if (call === 1) return firstPromise;
          return Promise.resolve(responseRun2);
        }
        return Promise.reject(new Error(`Unexpected path: ${path}`));
      });

      render(<BallFlightPage />);
      await waitFor(() => {
        expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
      });

      // Launch slow Run 1
      fireEvent.click(screen.getByTestId("simulate-btn"));

      // Change input and launch fast Run 2
      fireEvent.change(
        screen.getByLabelText(
          new RegExp(
            getFieldMetadata("ball_flight.ball_speed").label,
            "i",
          ),
        ),
        { target: { value: "80" } },
      );
      fireEvent.click(screen.getByTestId("simulate-btn"));

      // Run 2 completes first
      await waitFor(() => {
        expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("80 m/s");
      });
      expect(screen.getByText("Run 2 Waterloo")).toBeInTheDocument();

      // Now Run 1 finishes late
      resolveFirst(responseRun1);

      // Ensure Run 1 did NOT overwrite Run 2
      await waitFor(() => {
        expect(screen.queryByText("Run 1 Waterloo")).not.toBeInTheDocument();
      });
      expect(screen.getByText("Run 2 Waterloo")).toBeInTheDocument();
      expect(screen.getByTestId("snapshot-summary")).toHaveTextContent("80 m/s");
    });

    it("displays model coefficients returned by the API", async () => {
      const responseWithCoeffs: BallFlightSimulationResponse = {
        ...makeResult("waterloo_penner", "Waterloo/Penner"),
        results: [
          {
            ...makeResult("waterloo_penner", "Waterloo/Penner"),
            coefficients: { cd: 0.25, cl: 0.18, spin_decay: 0.05 },
          },
        ],
        spin_readout: makeSpinReadout(2600, 0, 3.0),
        impact_contract: IMPACT_CONTRACT,
      };

      apiFetchMock.mockImplementation((path: string) => {
        if (path === "/api/tools/ball-flight/models") {
          return Promise.resolve({ models: MODELS });
        }
        if (path === "/api/tools/ball-flight/simulate") {
          return Promise.resolve(responseWithCoeffs);
        }
        return Promise.reject(new Error(`Unexpected path: ${path}`));
      });

      render(<BallFlightPage />);
      await waitFor(() => {
        expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
      });

      fireEvent.click(screen.getByTestId("simulate-btn"));

      await waitFor(() => {
        expect(
          screen.getByTestId("coefficients-waterloo_penner"),
        ).toBeInTheDocument();
      });
      expect(
        screen.getByTestId("coefficients-waterloo_penner"),
      ).toHaveTextContent("cd=0.25");
      expect(
        screen.getByTestId("coefficients-waterloo_penner"),
      ).toHaveTextContent("cl=0.18");
    });

    it("announces status transitions to assistive technology via WCAG live region", async () => {
      mockApi();
      render(<BallFlightPage />);
      await waitFor(() => {
        expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
      });

      const announcer = screen.getByTestId("ball-flight-status-announcer");
      expect(announcer).toHaveAttribute("aria-live", "polite");
      expect(announcer).toHaveAttribute("role", "status");

      fireEvent.click(screen.getByTestId("simulate-btn"));

      await waitFor(() => {
        expect(announcer).toHaveTextContent(/simulation complete/i);
      });
    });
  });
});

// Spin axis view and illustrative impact compression — issue #18320
//
// Domain logic (readout, curve direction, slowdown factor, spin axis,
// illustrative impact contract) lives in the shared headless core
// `src/shared/python/physics/ball_flight_spin_view.py`; this suite covers the
// SVG renderer and the page consuming the API payload (#18328).

describe("spin renderer geometry (#18320)", () => {
  it("rotates the ball about its tilted spin axis and keeps the near hemisphere", () => {
    const tilt = (15 * Math.PI) / 180;
    const axis = [0, -Math.cos(tilt), Math.sin(tilt)] as const;
    expect(Math.hypot(...axis)).toBeCloseTo(1, 12);
    const rotated = rotateAboutAxis([0, 0, 1], axis, Math.PI);
    expect(Math.hypot(...rotated)).toBeCloseTo(1, 12);
    const along = rotated[0] * axis[0] + rotated[1] * axis[1] + rotated[2] * axis[2];
    expect(along).toBeCloseTo(Math.sin((15 * Math.PI) / 180), 12);
    const pts = projectBallPoints([[0, 0, 1], [-1, 0, 0], [1, 0, 0]], [0, -1, 0], 0);
    expect(pts).toHaveLength(2);
    expect(Math.max(...pts.map((p) => p.depth))).toBeCloseTo(1, 10);
  });

  it("compresses the ball against the clubface at peak contact (illustrative)", () => {
    const contactSpan = IMPACT_CONTRACT.contact_end - IMPACT_CONTRACT.approach_end;
    const peak = impactFrameAt(
      IMPACT_CONTRACT.approach_end + contactSpan * 0.5,
      IMPACT_CONTRACT,
    );
    expect(peak.phase).toBe("contact");
    expect(peak.compression).toBeCloseTo(1, 10);
    expect(peak.ballRx).toBeCloseTo(
      20 * (1 - IMPACT_CONTRACT.compression_fraction),
      10,
    );
    expect(peak.ballRx * peak.ballRy).toBeCloseTo(20 * 20, 10); // area conserved
    expect(peak.ballCx + peak.ballRx).toBeCloseTo(135, 10); // stays on the face
    expect(peak.ballRy).toBeGreaterThan(peak.ballRx);
    expect(impactFrameAt(0.1, IMPACT_CONTRACT)).toMatchObject({
      phase: "approach",
      compression: 0,
    });
  });
});

describe("BallFlightPage — spin axis and illustrative impact (#18320)", () => {
  beforeEach(() => {
    apiFetchMock.mockReset();
    mockApi();
  });

  it("draws the spinning ball from the committed launch conditions with the slowdown stated", async () => {
    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("ball-spin-impact-panel")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Spin rate/), { target: { value: "3000" } });
    fireEvent.change(screen.getByLabelText(/Spin-axis tilt/), { target: { value: "12" } });
    fireEvent.click(screen.getByTestId("simulate-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("ball-spin-impact-panel")).toBeInTheDocument();
    });
    expect(screen.getByTestId("spin-rate-readout")).toHaveTextContent("3,000 RPM");
    expect(screen.getByTestId("spin-axis-tilt-readout")).toHaveTextContent("+12.0°");
    expect(screen.getByTestId("curve-direction-readout")).toHaveTextContent("Draw / hook — curves left");
    expect(screen.getByTestId("curve-arrow-left")).toBeInTheDocument();
    expect(screen.getByTestId("spin-slowdown-readout")).toHaveTextContent("1/60");
    expect(screen.getByTestId("compression-illustrative-badge")).toHaveTextContent(/illustrative/i);
    expect(screen.getByTestId("impact-compression-view")).toBeInTheDocument();
  });

  it("keeps the spin readout tied to the drawn run after the form is edited", async () => {
    render(<BallFlightPage />);
    await waitFor(() => {
      expect(screen.getByText("Nathan")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("simulate-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("ball-spin-impact-panel")).toBeInTheDocument();
    });
    const before = screen.getByTestId("ball-spin-impact-panel").textContent;
    fireEvent.change(screen.getByLabelText(/Spin rate/), { target: { value: "5000" } });
    fireEvent.change(screen.getByLabelText(/Spin-axis tilt/), { target: { value: "-20" } });
    expect(screen.getByTestId("spin-rate-readout")).toHaveTextContent("2,600 RPM");
    expect(screen.getByTestId("ball-spin-impact-panel").textContent).toBe(before);
  });
});
