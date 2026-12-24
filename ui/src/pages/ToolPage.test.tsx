/** Tests for the generic, contract-driven tool page (#17283). */

import { afterEach, describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { RoutedContent } from "@/App";

vi.mock("@/pages/Terrain", () => ({ TerrainPage: () => <h1>Static Page</h1> }));

const TEXT = { type: "string" };
const CONTRACT = {
  schema_version: 1,
  tool_id: "demo",
  title: "Demo Tool",
  input_schema: {
    type: "object",
    // Declared out of page order; `spin` and `notes` have no hint.
    properties: {
      spin: { type: "integer", title: "Spin" },
      notes: TEXT,
      tag: TEXT,
      club: TEXT,
      loft: TEXT,
      mass: { type: "number", title: "Mass", default: 80 },
    },
    required: ["mass"],
  },
  ui_hints: {
    groups: [
      { id: "player", title: "Player" },
      { id: "setup", title: "Setup" },
      { id: "empty", title: "Empty" },
    ],
    fields: {
      tag: { control: "text", order: 0 },
      club: { control: "text", group: "setup", order: 4 },
      loft: { control: "text", group: "setup", order: 1 },
      mass: { control: "number", group: "player", order: 0, unit: "kg" },
    },
  },
  results: [
    {
      kind: "shots",
      media_type: "application/json",
      viewer: "dispersion_chart",
      title: "Shot Pattern",
    },
    {
      kind: "video",
      media_type: "video/mp4",
      viewer: "download",
      title: "Swing Video",
    },
  ],
};

const reply = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });

/** Open a tool page whose contract requests get `replies`, in order. */
function open(path: string, ...replies: (Response | Promise<Response>)[]) {
  const mock = vi.fn();
  replies.forEach((item) => mock.mockReturnValueOnce(Promise.resolve(item)));
  vi.stubGlobal("fetch", mock);
  render(
    <MemoryRouter initialEntries={[path]}>
      <RoutedContent />
    </MemoryRouter>,
  );
  return mock;
}

const findTitle = () =>
  screen.findByRole("heading", { level: 1, name: "Demo Tool" });

describe("ToolPage", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("lets a static tool route win over the generic one", async () => {
    const mock = open("/tools/terrain");
    expect(await screen.findByText("Static Page")).toBeInTheDocument();
    expect(mock).not.toHaveBeenCalled();
  });

  it("shows groups and fields in contract order, unhinted inputs last", async () => {
    open("/tools/demo", reply(CONTRACT));
    await findTitle();
    const groups = [...document.querySelectorAll("fieldset")].map((group) => [
      group.querySelector("legend")?.textContent,
      ...[...group.querySelectorAll("[data-field]")].map((field) =>
        field.getAttribute("data-field"),
      ),
    ]);
    expect(groups).toEqual([
      ["Player", "mass"],
      ["Setup", "loft", "club"],
      ["Other Inputs", "tag", "notes", "spin"],
    ]);
    const mass = screen.getByRole("spinbutton", { name: "Mass" });
    expect(mass).toHaveValue(80);
    expect(mass).toHaveAccessibleDescription("kg · Required");
  });

  it("lists every declared result with its viewer", async () => {
    open("/tools/demo", reply(CONTRACT));
    await findTitle();
    const results = screen.getByRole("region", { name: "Results" });
    const items = within(results).getAllByRole("listitem");
    expect(items.map((item) => item.textContent)).toEqual([
      "Shot Patternapplication/jsonViewer: Dispersion Chart",
      "Swing Videovideo/mp4Viewer: Download",
    ]);
  });

  it("shows loading, then an error that Retry recovers from", async () => {
    let answer!: (response: Response) => void;
    const first = new Promise<Response>((resolve) => (answer = resolve));
    const mock = open("/tools/demo", first, reply(CONTRACT));
    expect(await screen.findByText("Loading Tool…")).toBeVisible();
    answer(reply({ detail: "Backend is down" }, 500));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Tool Unavailable");
    expect(alert).toHaveTextContent("Backend is down");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await findTitle()).toBeVisible();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(mock).toHaveBeenCalledTimes(2);
  });

  it("alerts on a malformed contract, naming the bad path", async () => {
    open("/tools/demo", reply({ ...CONTRACT, schema_version: 2 }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Invalid Tool Contract");
    expect(alert).toHaveTextContent("schema_version must be 1");
  });

  it("shows the not-found page for a tool without a contract", async () => {
    open("/tools/nope", reply({ detail: "no contract" }, 404));
    expect(await screen.findByText("Page not found")).toBeVisible();
    expect(screen.getByText(/No tool contract matches/)).toHaveTextContent(
      "/tools/nope",
    );
  });
});
