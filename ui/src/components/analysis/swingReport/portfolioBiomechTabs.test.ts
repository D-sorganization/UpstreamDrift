import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { fireEvent, screen, within } from "@testing-library/react";
import { mountPortfolio } from "../../../../../src/shared/python/reporting/swing_report/portfolio.mjs";
import page from "./fixtures/portfolioPage.json";

type MutablePage = {
  reports: Array<{
    plane_inclination_deg?: number | null;
    report: {
      manifest: {
        conventions: { plane: { normal: number[] } };
        metrics: Record<string, unknown>;
      };
      curves: { series: Record<string, { units: string; values: unknown[] }> };
    };
  }>;
};

let root: HTMLElement;
let unmount: () => void;

const tab = (name: string) =>
  fireEvent.click(screen.getByRole("tab", { name }));
const open = (name: RegExp) =>
  fireEvent.click(screen.getByRole("link", { name }));

function mount(data: object = page) {
  unmount = mountPortfolio(root, data);
  open(/^Before/);
}

beforeEach(() => {
  root = document.body.appendChild(document.createElement("div"));
});

afterEach(() => {
  unmount();
  root.remove();
});

describe("portfolio biomechanics tabs: Forces/Torques, Swing Planes, Grip/Stance", () => {
  it("shows the fitted swing plane with its window, normal and fit residual", () => {
    mount();
    tab("Swing Planes");
    const panel = screen.getByRole("tabpanel");
    expect(
      screen.getByRole("table", { name: "Functional Swing Plane" }),
    ).toBeVisible();
    expect(within(panel).getByText(/40\.0 deg/)).toBeVisible();
    expect(within(panel).getByText(/900\.0 to 1100\.0/)).toBeVisible();
    expect(within(panel).getByText(/0\.6427876/)).toBeVisible();
  });

  it("explains missing force and torque channels instead of inventing values", () => {
    mount();
    tab("Forces/Torques");
    const panel = screen.getByRole("tabpanel");
    expect(
      within(panel).getByText(/No force or torque channels/),
    ).toBeVisible();
    expect(within(panel).queryByRole("table")).toBeNull();
    expect(panel.textContent).not.toMatch(/NaN|Infinity/);
  });

  it("explains missing grip and stance sensitivity channels instead of inventing values", () => {
    mount();
    tab("Grip/Stance Sensitivity");
    const panel = screen.getByRole("tabpanel");
    expect(
      within(panel).getByText(/No grip or stance sensitivity channels/),
    ).toBeVisible();
    expect(within(panel).queryByRole("table")).toBeNull();
  });

  it("shows real force channels from the report when they are present", () => {
    const data = structuredClone(page) as unknown as MutablePage;
    const report = data.reports[0].report;
    report.manifest.metrics.lead_force_impact = {
      units: "N",
      value: 420,
      bounds: [400, 440],
      provenance: "measured",
      event: "Impact",
    };
    report.curves.series.lead_force_x = {
      units: "N",
      values: report.curves.series.lead_flexion.values.map(() => 100),
    };
    mount(data);
    tab("Forces/Torques");
    expect(
      screen.getByRole("table", { name: "Forces and Torques" }),
    ).toBeVisible();
    expect(screen.getByText(/420\.0 N/)).toBeVisible();
    expect(screen.getByRole("img", { name: /N/ })).toBeVisible();
  });

  it("shows real grip channels from the report when they are present", () => {
    const data = structuredClone(page) as unknown as MutablePage;
    data.reports[0].report.manifest.metrics.grip_pressure_impact = {
      units: "kPa",
      value: 55,
      bounds: [50, 60],
      provenance: "simulated",
      event: "Impact",
    };
    mount(data);
    tab("Grip/Stance Sensitivity");
    expect(
      screen.getByRole("table", { name: "Grip and Stance Sensitivity" }),
    ).toBeVisible();
    expect(screen.getByText(/55\.0 kPa/)).toBeVisible();
    expect(screen.getByText(/Simulated/)).toBeVisible();
  });

  it("explains an invalid swing plane without crashing or printing NaN", () => {
    const data = structuredClone(page) as unknown as MutablePage;
    data.reports[0].report.manifest.conventions.plane.normal = [0, 0, 0];
    data.reports[0].plane_inclination_deg = null;
    mount(data);
    tab("Swing Planes");
    const panel = screen.getByRole("tabpanel");
    expect(within(panel).getByText(/Plane Normal/)).toBeVisible();
    expect(within(panel).getByText(/unavailable/i)).toBeVisible();
    expect(panel.textContent).not.toMatch(/NaN|Infinity/);
  });
});
