import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { RoutedContent } from "@/App";
import "@/components/viewers/DispersionChartViewer";
import { exampleContract, exampleRun, listContract, withValue } from "@/test/toolContractExample";

// Load the real route module before the first render. Under parallel CI load
// a cold transform can outlast the DOM query while Suspense still shows its fallback.
beforeAll(async () => {
  await import("./ToolPage");
});

const fetchMock = vi.fn<typeof fetch>();
const respond = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

function renderPage() {
  return render(
    <MemoryRouter initialEntries={["/tools/example_tool"]}>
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

  it("offers a list input as a multi-select with its default chosen (#17336)", async () => {
    fetchMock.mockImplementation(async () => respond(listContract()));
    renderPage();
    const engines = await screen.findByRole("listbox", { name: "Engines" });
    expect(engines).toHaveValue(["pendulum_stub"]);
    expect(within(engines).getAllByRole("option").map((o) => o.textContent)).toEqual([
      "mujoco", "drake", "pinocchio", "pendulum_stub",
    ]);
    await userEvent.selectOptions(engines, "drake");
    expect(engines).toHaveValue(["drake", "pendulum_stub"]);
    expect(screen.getByRole("listbox", { name: "Items (required)" })).toHaveValue([]);
    expect(screen.getByRole("combobox", { name: "Package (required)" })).toHaveValue("default");
  });

  it("lists each result with its viewer", async () => {
    renderPage();
    const results = await screen.findByRole("list", { name: "Results" });
    expect(within(results).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      expect.stringMatching(/Dispersion.*Dispersion chart/),
      expect.stringMatching(/Shot Table.*Download/),
    ]);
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

describe("ToolPage runs (#17335)", () => {
  type Reply = [body: unknown, status?: number];
  const RUNS = "/api/v1/tool-contracts/example_tool/runs";
  const RESULTS = {
    dispersion: { schema_version: "dispersion-chart/1", shots: [{ carry_m: 200, offline_m: 3 }] },
    csv: "carry\n200",
  };
  const DONE = { status: "completed", progress_percent: 100, results: RESULTS };
  const createObjectURL = vi.fn<(blob: Blob) => string>(() => "blob:result");
  const revokeObjectURL = vi.fn();
  let contract: unknown;

  const runCalls = () => fetchMock.mock.calls.filter(([url]) => String(url).includes("/runs"));
  const tick = (ms = 1000) => act(() => vi.advanceTimersByTimeAsync(ms));
  const pane = () => within(screen.getByRole("region", { name: "Results" }));
  const runButton = () => pane().getByRole("button", { name: "Run" });

  async function submit(...replies: Reply[]) {
    fetchMock.mockReset().mockImplementation(async (url) => {
      if (!String(url).includes("/runs")) return respond(contract);
      return respond(...(replies.length > 1 ? replies.shift()! : replies[0]));
    });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTimeAsync });
    const view = renderPage();
    await user.type(await screen.findByRole("spinbutton", { name: "Shots (required)" }), "12");
    await user.selectOptions(screen.getByRole("combobox", { name: "Shape (required)" }), "draw");
    await user.click(runButton());
    await tick(0);
    return { user, ...view };
  }

  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    contract = exampleContract();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    vi.clearAllMocks();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("posts typed inputs, polls to results, stops polling and revokes blob on leave", async () => {
    const running = exampleRun({ status: "running", progress_percent: 40 });
    const { unmount } = await submit([exampleRun(), 202], [running], [{}, 500], [exampleRun(DONE)]);
    const [url, init] = runCalls()[0];
    expect(String(url)).toContain(RUNS);
    expect(JSON.parse(String(init?.body))).toEqual({
      inputs: { shape: "draw", shots: 12, face_sd: 2.5, seed: 7, wind: [1, 0, -2], mirror: true },
    });
    expect(pane().getByText("Run pending")).toHaveAttribute("role", "status");
    expect(runButton()).toBeDisabled();
    await tick();
    expect(screen.getByText("Run running")).toHaveAttribute("role", "status");
    expect(screen.getByRole("progressbar")).toHaveAttribute("value", "40");
    await tick(2000);
    expect(await screen.findByRole("region", { name: "Shot Dispersion" })).toBeVisible();
    const link = screen.getByRole("link", { name: "Download Shot Table" });
    expect(link).toHaveAttribute("href", "blob:result");
    expect(link).toHaveAttribute("download", "example_tool-csv.csv");
    expect(createObjectURL.mock.calls[0][0].type).toBe("text/csv");
    expect(runButton()).toBeEnabled();
    expect(screen.queryByRole("progressbar")).toBeNull();
    await tick(5000);
    expect(runCalls()).toHaveLength(4);
    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:result");
  });

  it("offers a JSON result as .json and marks an absent declared result", async () => {
    contract = withValue(["results", 1, "media_type"], "application/json");
    await submit([exampleRun({ ...DONE, results: { csv: { carry: 200 } } }), 202]);
    expect(screen.getByRole("link", { name: "Download Shot Table" }))
      .toHaveAttribute("download", "example_tool-csv.json");
    expect(createObjectURL.mock.calls[0][0].size).toBe(JSON.stringify({ carry: 200 }, null, 2).length);
    expect(screen.getByText("No result")).toBeVisible();
  });

  it("stops polling when the page is left", async () => {
    const { unmount } = await submit([exampleRun(), 202]);
    await tick();
    expect(runCalls()).toHaveLength(2);
    unmount();
    await tick(5000);
    expect(runCalls()).toHaveLength(2);
  });

  it("puts each 422 message at its field, focuses the first and clears on retry", async () => {
    const messages = { shots: "too many", wind: "too windy", mirror: "no mirror", ghost: "not an input", "": "clash" };
    const errors = Object.entries(messages).map(([field, message]) => ({ field, message }));
    const { user, container } = await submit([{ detail: { code: "invalid_tool_inputs", errors } }, 422], [exampleRun(), 202]);
    const shots = screen.getByRole("spinbutton", { name: "Shots (required)" });
    expect(shots).toHaveFocus();
    for (const [name, message] of [["shots", "too many"], ["wind.0", "too windy"], ["mirror", "no mirror"]]) {
      const control = container.querySelector(`[name="${name}"]`);
      expect(control).toHaveAttribute("aria-invalid", "true");
      expect(control).toHaveAccessibleDescription(message);
    }
    expect(screen.getByRole("spinbutton", { name: "Seed" })).not.toHaveAttribute("aria-invalid");
    const summary = pane().getByRole("alert");
    expect(summary).toHaveTextContent(/ghost: not an input; clash/);
    expect(summary).not.toHaveTextContent("too windy");
    await user.click(runButton());
    await tick(0);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(shots).not.toHaveAttribute("aria-invalid");
  });

  it.each<[string, Reply[], RegExp]>([
    ["no runner", [[{ detail: { code: "tool_not_runnable", message: "no runner" } }, 409]], /cannot be run from here yet.*no runner/],
    ["a full server", [[{ detail: { code: "run_capacity_saturated", message: "try later" } }, 429]], /^try later$/],
    ["a failed run", [[exampleRun({ status: "failed", error: "ValueError: bad dt" }), 202]], /ValueError: bad dt/],
    ["polls that keep failing", [[exampleRun(), 202], [{ detail: "server is down" }, 500]], /^server is down$/],
    ["a run of other inputs", [[exampleRun(), 202], [exampleRun({ ...DONE, input_digest: "d2" })]], /other inputs/],
  ])("shows an alert, no result and enabled Run for %s", async (_name, replies, message) => {
    await submit(...replies);
    await tick(2500);
    expect(pane().getByRole("alert")).toHaveTextContent(message);
    expect(screen.queryByRole("link", { name: /Download/ })).toBeNull();
    expect(runButton()).toBeEnabled();
  });

  it("cancels a run and stops polling", async () => {
    const { user } = await submit([exampleRun(), 202], [exampleRun({ status: "cancelled" })]);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await tick(0);
    expect(String(runCalls()[1][0])).toContain(`${RUNS}/run-1/cancel`);
    expect(screen.getByText("Run cancelled")).toHaveAttribute("role", "status");
    await tick(5000);
    expect(runCalls()).toHaveLength(2);
  });
});
