import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { DispersionChartViewer } from "./DispersionChartViewer";

const VERSION = { schema_version: "dispersion-chart/1" };
const SHOTS = [
  { carry_m: 210.54, offline_m: -4.2, series: "Driver" },
  { carry_m: 150, offline_m: 6 },
];
const ROWS = [
  ["1", "Driver", "210.5", "-4.2"],
  ["2", "—", "150.0", "6.0"],
];

const show = (shots: unknown) =>
  render(<DispersionChartViewer document={{ ...VERSION, shots }} />);
const tab = (name: string) => screen.getByRole("tab", { name });
const tableRows = () =>
  screen
    .getAllByRole("row")
    .slice(1)
    .map((row) => Array.from(row.children, (cell) => cell.textContent));

afterEach(() => vi.restoreAllMocks());

it("shows the chart, summary and every shot side by side on desktop", () => {
  show(SHOTS);
  expect(screen.queryByRole("tablist")).toBeNull();
  expect(screen.getByRole("img", { name: /Chart: 2 Shots/ })).toBeVisible();
  expect(screen.getByText("Mean Carry").nextSibling).toHaveTextContent("180.3");
  expect(screen.getByRole("table", { name: "Shot Data" })).toBeVisible();
  expect(tableRows()).toEqual(ROWS);
});

it("switches keyboard-reachable tabs on a phone", async () => {
  const phone = { ...window.matchMedia(""), matches: true };
  vi.spyOn(window, "matchMedia").mockReturnValue(phone);
  const user = userEvent.setup();
  show(SHOTS);
  expect(screen.getByRole("tabpanel", { name: "Chart" })).toBeVisible();
  expect(screen.queryByRole("table")).toBeNull();

  await user.tab();
  expect(tab("Chart")).toHaveFocus();
  await user.keyboard("{ArrowRight}");
  expect(tab("Data")).toHaveFocus();
  expect(tab("Data")).toHaveAttribute("aria-selected", "true");
  expect(screen.getByRole("tabpanel", { name: "Data" })).toBeVisible();
  expect(screen.queryByRole("img")).toBeNull();
  expect(tableRows()).toEqual(ROWS);

  await user.keyboard("{ArrowLeft}");
  expect(tab("Chart")).toHaveFocus();
  await user.click(tab("Data"));
  expect(tableRows()).toEqual(ROWS);
});

it.each([
  ["status", "No Shots to Display", []],
  ["alert", "shots[1].offline_m", [SHOTS[0], { carry_m: 150 }]],
])("shows a %s and no data: %s", (role, message, shots) => {
  show(shots);
  expect(screen.getByRole(role)).toHaveTextContent(message);
  expect(screen.queryByRole("table")).toBeNull();
});
