/** Tests for the contract-driven input: every control kind (#17283). */

import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ControlKind, JsonObject } from "@/api/toolContract";
import { ToolInput } from "./ToolInput";

function show(
  schema: JsonObject,
  control?: ControlKind,
  { required = false, unit = "", help = "" } = {},
) {
  const hint = control && { control, order: 0, unit, help };
  render(<ToolInput field={{ name: "raw_name", schema, hint, required }} />);
}

const LOFT = { type: "number", title: "Loft", minimum: 5, maximum: 20 };
const CLUB = { type: "string", title: "Club", enum: ["Iron", "Driver"] };
const VIEWS = {
  type: "array",
  title: "Views",
  items: { type: "string", enum: ["front", "side"] },
  default: ["side"],
};

describe("ToolInput", () => {
  it("wires label, unit, help, required marker, limits and default", () => {
    const schema = { ...LOFT, default: 10 };
    show(schema, "number", { required: true, unit: "deg", help: "Face loft." });
    const loft = screen.getByRole("spinbutton", { name: "Loft" });
    expect(loft).toHaveValue(10);
    expect(loft).toHaveAttribute("min", "5");
    expect(loft).toHaveAttribute("max", "20");
    expect(loft).toHaveAttribute("step", "any");
    expect(loft).toHaveAttribute("aria-required", "true");
    expect(loft).toHaveAccessibleDescription("deg · Required Face loft.");
    expect(screen.getByText("deg · Required")).toBeVisible();
  });

  it("adds no marker or description to a plain optional input", () => {
    show({ type: "string", default: "a1" }, "text");
    const input = screen.getByRole("textbox", { name: "raw_name" });
    expect(input).toHaveValue("a1");
    expect(input).not.toHaveAttribute("aria-required");
    expect(input).not.toHaveAttribute("aria-describedby");
  });

  it("renders a slider with its bounds and current value", () => {
    show({ ...LOFT, default: 10 }, "slider", { required: true });
    const loft = screen.getByRole("slider", { name: "Loft" });
    expect(loft).toHaveValue("10");
    expect(loft).toHaveAttribute("max", "20");
    expect(loft).toHaveAccessibleDescription("Required");
    fireEvent.change(loft, { target: { value: "12.5" } });
    expect(screen.getByText("12.5")).toBeVisible();
  });

  it("does not invent a range for a slider without bounds", () => {
    show({ type: "number", title: "Loft" }, "slider");
    expect(screen.getByRole("spinbutton", { name: "Loft" })).toHaveValue(null);
  });

  it("renders a select without choosing for the user", async () => {
    show(CLUB, "select");
    const club = screen.getByRole("combobox", { name: "Club" });
    expect(club).toHaveValue("");
    const options = within(club).getAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual([
      "Choose an Option",
      "Iron",
      "Driver",
    ]);
    await userEvent.selectOptions(club, "Driver");
    expect(club).toHaveValue("Driver");
  });

  it("preselects the default of a select", () => {
    show({ ...CLUB, default: "Driver" }, "select");
    expect(screen.getByRole("combobox")).toHaveValue("Driver");
    expect(screen.getAllByRole("option")).toHaveLength(2);
  });

  it("renders a select over an array as a checkbox group", async () => {
    show(VIEWS, "select", { required: true });
    const views = screen.getByRole("group", { name: "Views" });
    expect(views).toHaveAccessibleDescription("Required");
    const front = within(views).getByRole("checkbox", { name: "front" });
    expect(front).not.toBeChecked();
    expect(within(views).getByRole("checkbox", { name: "side" })).toBeChecked();
    await userEvent.click(front);
    expect(front).toBeChecked();
  });

  it("renders a toggle that its label switches", async () => {
    show({ type: "boolean", title: "Wind", default: true }, "toggle");
    const wind = screen.getByRole("switch", { name: "Wind" });
    expect(wind).toBeChecked();
    await userEvent.click(screen.getByText("Wind"));
    expect(wind).not.toBeChecked();
  });

  it("renders a file picker", () => {
    show({ type: "string", title: "Bundle" }, "file");
    expect(screen.getByLabelText("Bundle")).toHaveAttribute("type", "file");
  });

  it("renders a vector3 as three labelled numbers", () => {
    const schema = { type: "array", title: "Offset", default: [1, 0, -3] };
    show(schema, "vector3", { unit: "m" });
    const offset = screen.getByRole("group", { name: "Offset" });
    expect(offset).toHaveAccessibleDescription("m");
    for (const [axis, value] of Object.entries({ X: 1, Y: 0, Z: -3 })) {
      const input = within(offset).getByRole("spinbutton", { name: axis });
      expect(input).toHaveValue(value);
    }
  });

  it.each<[string, JsonObject, string]>([
    ["integer", { type: "integer" }, "spinbutton"],
    ["boolean", { type: "boolean" }, "switch"],
    ["enum", CLUB, "combobox"],
    ["string", { type: "string" }, "textbox"],
  ])("derives the control of an unhinted %s", (_type, schema, role) => {
    show(schema);
    expect(screen.getByRole(role)).toBeInTheDocument();
  });
});
