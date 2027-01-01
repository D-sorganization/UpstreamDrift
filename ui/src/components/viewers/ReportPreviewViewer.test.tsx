import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { ReportPreviewViewer } from "./ReportPreviewViewer";

const ROWS = [
  { label: "Peak Speed", value: 41.56789, unit: "m/s" },
  { label: "Tempo", value: "Smooth" },
];
const SECTIONS = [
  { heading: "Overview", paragraphs: ["First <b>note</b>."] },
  { heading: "Speeds", rows: ROWS },
];
const PDF = { name: "a.pdf", media_type: "application/pdf", href: "x/a.pdf" };
const RAW = { name: "Raw", media_type: "text/csv", href: "https://a.test/raw" };
const ARTIFACTS = [{ ...PDF, size_bytes: 999_950 }, RAW];

const VERSION = { schema_version: "report-preview/1", title: "Swing Summary" };
const show = (sections: unknown, artifacts: unknown) =>
  render(
    <ReportPreviewViewer document={{ ...VERSION, sections, artifacts }} />,
  );
const tab = (name: string) => screen.getByRole("tab", { name });
const headings = () =>
  screen.getAllByRole("heading").map((h) => `${h.tagName} ${h.textContent}`);

afterEach(() => vi.restoreAllMocks());

it("shows the report beside its artifacts on desktop", () => {
  const { container } = show(SECTIONS, ARTIFACTS);
  expect(screen.queryByRole("tablist")).toBeNull();
  const titles = ["H2 Swing Summary", "H3 Overview", "H3 Speeds"];
  expect(headings()).toEqual([...titles, "H2 Artifacts"]);
  expect(screen.getByText("First <b>note</b>.")).toBeVisible();
  expect(container.querySelector("b")).toBeNull();
  const table = screen.getByRole("table", { name: "Speeds" });
  const cells = within(table)
    .getAllByRole("row")
    .map((row) => Array.from(row.children, (cell) => cell.textContent));
  expect(cells).toEqual([
    ["Peak Speed", "41.56789 m/s"],
    ["Tempo", "Smooth"],
  ]);
});

it("names each artifact link by name, type and size", () => {
  show([], [...ARTIFACTS, { ...PDF, size_bytes: 999 }]);
  const links = screen.getAllByRole("link");
  expect(links[0]).toHaveAttribute("href", PDF.href);
  expect(links[1]).toHaveAttribute("href", RAW.href);
  expect(links[0]).toHaveAccessibleName("a.pdf application/pdf, 1.0 MB");
  expect(links[1]).toHaveAccessibleName("Raw text/csv");
  expect(links[2]).toHaveAccessibleName("a.pdf application/pdf, 999 B");
  for (const link of links) {
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(link).toHaveAttribute("download");
  }
});

it("switches keyboard-reachable tabs on a phone", async () => {
  const phone = { ...window.matchMedia(""), matches: true };
  vi.spyOn(window, "matchMedia").mockReturnValue(phone);
  const user = userEvent.setup();
  show(SECTIONS, ARTIFACTS);
  expect(screen.getByRole("tabpanel", { name: "Report" })).toBeVisible();
  expect(screen.queryByRole("link")).toBeNull();

  await user.tab();
  expect(tab("Report")).toHaveFocus();
  expect(tab("Artifacts")).toHaveAttribute("tabindex", "-1");
  await user.keyboard("{ArrowRight}");
  expect(tab("Artifacts")).toHaveFocus();
  expect(tab("Artifacts")).toHaveAttribute("aria-selected", "true");
  expect(screen.getByRole("tabpanel", { name: "Artifacts" })).toBeVisible();
  expect(screen.getAllByRole("link")).toHaveLength(2);
  expect(screen.queryByRole("table")).toBeNull();

  await user.keyboard("{ArrowLeft}");
  expect(tab("Report")).toHaveFocus();
  await user.click(tab("Artifacts"));
  expect(screen.getAllByRole("link")).toHaveLength(2);
});

it("shows an empty state without sections or artifacts", () => {
  show([], []);
  expect(screen.getByRole("status")).toHaveTextContent("No Report to Display");
  expect(screen.queryByRole("heading")).toBeNull();
});

it("shows an alert and no link for a malformed document", () => {
  show(SECTIONS, [{ ...PDF, href: "javascript:alert(1)" }]);
  expect(screen.getByRole("alert")).toHaveTextContent("artifacts[0].href");
  expect(screen.queryByRole("link")).toBeNull();
});
