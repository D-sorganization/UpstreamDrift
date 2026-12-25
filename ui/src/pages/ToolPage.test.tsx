import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { RoutedContent } from "@/App";
import { arraySelectContract, exampleContract, withValue } from "@/test/toolContractExample";

const fetchMock = vi.fn<typeof fetch>();
const respond = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

function renderPage(toolId = "example_tool") {
  return render(
    <MemoryRouter initialEntries={[`/tools/${toolId}`]}>
      <RoutedContent />
    </MemoryRouter>,
  );
}

describe("ToolPage (#17283)", () => {
  beforeEach(() => {
    fetchMock.mockReset().mockImplementation(async () => respond(exampleContract()));
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders every control kind with a label, unit and schema limits", async () => {
    renderPage();
    expect(await screen.findByRole("heading", { level: 1, name: "Example Tool" })).toBeVisible();
    const face = screen.getByRole("slider", { name: "Face Spread (deg)" });
    expect(face).toHaveAttribute("max", "10");
    expect(face).toHaveValue("2.5");
    expect(face).toHaveAccessibleDescription("Face angle spread at impact.");
    // A slider needs both ends; with one missing the page asks for a number.
    expect(screen.getByRole("spinbutton", { name: "Path Spread (deg)" })).toHaveAttribute("min", "0");
    const shots = screen.getByRole("spinbutton", { name: "Shots (required)" });
    expect(shots).toBeRequired();
    expect(shots).toHaveAttribute("step", "1");
    expect(screen.getByRole("spinbutton", { name: "Seed" })).toHaveValue(7);
    const shape = screen.getByRole("combobox", { name: "Shape (required)" });
    expect(within(shape).getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Select…", "straight", "draw", "fade",
    ]);
    expect(screen.getByRole("checkbox", { name: "Mirror" })).toBeChecked();
    expect(screen.getByLabelText("Shot File")).toHaveAttribute("type", "file");
    expect(screen.getByRole("textbox", { name: "Label" })).toBeVisible();
    const wind = screen.getByRole("group", { name: "Wind (m/s) (required)" });
    expect(["X", "Y", "Z"].map((axis) => within(wind).getByRole("spinbutton", { name: axis }))
      .map((input) => (input as HTMLInputElement).value)).toEqual(["1", "0", "-2"]);
  });

  it("keeps section order, shows unhinted inputs last and tabs in that order", async () => {
    const { container } = renderPage();
    await screen.findByRole("heading", { name: "Pattern" });
    expect(screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent)).toEqual([
      "Pattern", "Advanced", "Other Inputs", "Results",
    ]);
    const controls = [...container.querySelectorAll("form input, form select")];
    expect(controls[controls.length - 1]).toBe(screen.getByRole("textbox", { name: "notes" }));
    expect(screen.getByRole("combobox", { name: "club" })).toBe(controls[controls.length - 2]);
    const user = userEvent.setup();
    (controls[0] as HTMLElement).focus();
    for (const control of controls.slice(1)) {
      await user.tab();
      expect(control).toHaveFocus();
    }
  });

  it("lists each result with its viewer", async () => {
    renderPage();
    const results = await screen.findByRole("list", { name: "Results" });
    expect(within(results).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      expect.stringMatching(/Dispersion.*Dispersion chart/),
      expect.stringMatching(/Shot Table.*Download/),
    ]);
  });

  it("renders an array select as a multi-select with its default list chosen (#17336)", async () => {
    fetchMock.mockImplementation(async () => respond(arraySelectContract("engines")));
    renderPage("engines_tool");
    const engines = await screen.findByRole("listbox", { name: "Engines (required)" });
    expect(engines).toHaveAttribute("multiple");
    expect(within(engines).getAllByRole("option").map((option) => option.textContent)).toEqual([
      "mujoco", "drake", "pinocchio", "pendulum_stub",
    ]);
    const chosen = [...(engines as HTMLSelectElement).selectedOptions].map((option) => option.value);
    expect(chosen).toEqual(["pendulum_stub"]);
    expect(engines).toHaveAccessibleDescription(
      "Engine names to compare; each must be a recognised engine.",
    );
  });

  it("renders a served list without a default with nothing chosen (#17336)", async () => {
    fetchMock.mockImplementation(async () => respond(arraySelectContract("checked")));
    renderPage("checked_tool");
    const items = await screen.findByRole("listbox", { name: "Items (required)" });
    expect(within(items).getAllByRole("option")).toHaveLength(13);
    expect((items as HTMLSelectElement).selectedOptions).toHaveLength(0);
  });

  it("shows loading, then the 404 page for an unknown tool", async () => {
    let answer: (response: Response) => void = () => {};
    fetchMock.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    renderPage();
    expect(await screen.findByText("Loading tool…")).toBeVisible();
    answer(respond({ detail: "no such tool" }, 404));
    expect(await screen.findByRole("heading", { name: "Page not found" })).toBeVisible();
    expect(screen.getByText("/tools/example_tool")).toBeVisible();
  });

  it("names the fault in a malformed contract and recovers on retry", async () => {
    fetchMock.mockResolvedValueOnce(respond(withValue(["schema_version"], 2)));
    renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent(/schema_version/);
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("heading", { name: "Example Tool" })).toBeVisible();
  });
});
