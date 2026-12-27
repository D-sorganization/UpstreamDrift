import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { saveBlob } from "@/utils/saveBlob";
import type { KinematicsDocument } from "../kinematicsDocument";
import { PositionSheet } from "./PositionSheet";

vi.mock("@/utils/saveBlob", () => ({ saveBlob: vi.fn() }));

const clip: KinematicsDocument = {
  schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "z",
  joints: [{ name: "Sensitive label", parent: null }],
  frames: [[[0, 0, 0]], [[0, 1, 0]], [[2, 3, 4]]],
};

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const click = (name: string | RegExp) => fireEvent.click(button(name));

it("marks recorded samples and exports a self-contained sheet", async () => {
  const seek = vi.fn();
  const view = render(<PositionSheet data={clip} frame={0} seek={seek} />);
  click("Position Sheet");
  expect(button("Save Sequence SVG")).toBeDisabled();
  click(/^P4 /);
  click("Mark Position");
  click(/^P7 /);
  click("Mark Position");
  expect(screen.getByRole("alert")).toHaveTextContent("P4");
  view.rerender(<PositionSheet data={clip} frame={2} seek={seek} />);
  click("Mark Position");
  expect(screen.queryByRole("alert")).toBeNull();
  click(/^P4 /);
  click("Go to Pose");
  expect(seek).toHaveBeenCalledWith(0);
  fireEvent.change(screen.getByLabelText("Horizontal Axis"), { target: { value: "2" } });
  click("Save Sequence SVG");
  const [blob, name] = vi.mocked(saveBlob).mock.lastCall!;
  expect(name).toBe("swing-positions.svg");
  expect(blob.type).toBe("image/svg+xml");
  const xml = await blob.text();
  const doc = new DOMParser().parseFromString(xml, "image/svg+xml");
  expect(doc.querySelector("parsererror, script, image, foreignObject, a")).toBeNull();
  expect(xml).toContain("−20 ms");
  expect(xml).toContain("−Y");
  expect(xml).not.toContain("Sensitive label");
  expect(doc.querySelectorAll("circle")).toHaveLength(2);
  click("Remove Mark");
  expect(button("Go to Pose")).toBeDisabled();
  view.rerender(<PositionSheet data={{ ...clip }} frame={0} seek={seek} />);
  expect(button("Save Sequence SVG")).toBeDisabled();
});

it("retains marks while the sheet is collapsed", () => {
  render(<PositionSheet data={clip} frame={1} seek={vi.fn()} />);
  click("Position Sheet");
  click("Mark Position");
  click("Position Sheet");
  click("Position Sheet");
  expect(button(/^P1 /)).toHaveAccessibleName(/Frame 2/);
});

it("keeps focus when a mark is removed and drops a warning about an earlier clip", () => {
  const view = render(<PositionSheet data={clip} frame={1} seek={vi.fn()} />);
  click("Position Sheet");
  click("Mark Position");
  button("Remove Mark").focus();
  click("Remove Mark");
  expect(button("Mark Position")).toHaveFocus();
  click("Mark Position");
  click(/^P2 /);
  click("Mark Position");
  expect(screen.getByRole("alert")).toHaveTextContent("P1");
  view.rerender(<PositionSheet data={{ ...clip }} frame={0} seek={vi.fn()} />);
  expect(screen.queryByRole("alert")).toBeNull();
});

it("says what to look for and draws the opposite side as a turn, not a mirror", () => {
  const { container } = render(<PositionSheet data={clip} frame={2} seek={vi.fn()} />);
  click("Position Sheet");
  click(/^P9 /);
  expect(screen.getByText("Trail arm parallel to the ground after impact")).toBeVisible();
  click("Mark Position");
  const spot = () => {
    const mark = container.querySelector("button circle")!;
    return [mark.getAttribute("cx"), mark.getAttribute("cy")].map(Number);
  };
  const look = (side: string) => {
    const select = screen.getByLabelText("Horizontal Axis");
    const { value } = screen.getByRole<HTMLOptionElement>("option", { name: side });
    fireEvent.change(select, { target: { value } });
    return spot();
  };
  const [x, height] = look("+X");
  expect(x).toBeGreaterThan(114); // The clip ends at its highest X and Y.
  expect(look("−X")).toEqual([expect.closeTo(228 - x), height]);
  const [away] = look("−Y");
  expect(away).toBeLessThan(114);
  expect(look("+Y")).toEqual([expect.closeTo(228 - away), height]);
});
