import { act, fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { KinematicsDocument } from "../kinematicsDocument";
import { KinematicsViewer } from "../KinematicsViewer";
import { PairedView } from "./PairedView";

vi.mock("@/components/visualization/MocapSkeleton3D", () => ({
  default: () => <div>Orbit</div>,
}));

const data: KinematicsDocument = {
  schema_version: "kinematics-3d/1",
  frame_rate_hz: 50,
  up_axis: "z",
  joints: [{ name: "Base", parent: null }, { name: "Hand", parent: "Base" }],
  frames: [[[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [2, 3, 4]]],
};

function show() {
  return render(<PairedView data={data} frame={0} position={0} />);
}

function pinHand() {
  fireEvent.change(screen.getByLabelText("Focus Joint"), { target: { value: 1 } });
  fireEvent.click(screen.getByRole("button", { name: "Pin Frame" }));
}

it("projects a pinned hand in two views using the same clock", () => {
  const { rerender } = show();
  pinHand();
  rerender(<PairedView data={data} frame={1} position={1} />);
  expect(screen.getAllByRole("img")).toHaveLength(2);
  expect(screen.getByText("+1.000 m")).toBeVisible();
  expect(screen.getByText("−2.000 m")).toBeVisible();
  expect(screen.getByText("+3.000 m")).toBeVisible();
  fireEvent.change(screen.getByLabelText("Target Direction (°)"), { target: { value: 90 } });
  expect(screen.getByText("+2.000 m")).toBeVisible();
  expect(screen.queryByText("−2.000 m")).toBeNull();
});

it("moves the displayed pose between samples and retains the measured deltas", () => {
  const { container, rerender } = show();
  pinHand();
  const x = () => container.querySelector('circle[r="7"]')?.getAttribute("cx");
  const initial = x();
  rerender(<PairedView data={data} frame={0} position={0.5} />);
  expect(x()).not.toBe(initial);
  expect(screen.getAllByText("0.000 m")).toHaveLength(3);
  expect(screen.getByText(/Interpolated/)).toBeVisible();
});

it("drops the pin, selection and orientation on document replacement", () => {
  const { rerender } = show();
  pinHand();
  fireEvent.change(screen.getByLabelText("Target Direction (°)"), { target: { value: 24 } });
  rerender(<PairedView data={{ ...data }} frame={0} position={0} />);
  expect(screen.getByLabelText("Focus Joint")).toHaveValue("0");
  expect(screen.getByLabelText("Target Direction (°)")).toHaveValue("0");
  expect(screen.queryByRole("button", { name: "Clear Pin" })).toBeNull();
});

it("keeps the existing desktop layout available", async () => {
  vi.spyOn(window, "matchMedia").mockImplementation(() => ({
    matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  }) as never);
  render(<KinematicsViewer document={data} />);
  expect(await screen.findByText("Orbit")).toBeVisible();
  const toggle = screen.getByRole("button", { name: "Paired Views" });
  fireEvent.click(toggle);
  expect(screen.getByRole("region", { name: "Paired Projections" })).toBeVisible();
  fireEvent.click(toggle);
  expect(screen.getByRole("table")).toBeVisible();
});

it("wraps both ways on phones and steps under reduced motion", () => {
  vi.spyOn(window, "matchMedia").mockImplementation(() => ({
    matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  }) as never);
  render(<KinematicsViewer document={data} />);
  const scene = screen.getByRole("tab", { name: "Scene" });
  fireEvent.keyDown(scene, { key: "ArrowLeft" });
  const pair = screen.getByRole("tab", { name: "Paired Views" });
  expect(pair).toHaveFocus();
  fireEvent.click(screen.getByRole("button", { name: "Next Frame" }));
  expect(screen.getByText(/Recorded · Frame 2/)).toBeVisible();
  fireEvent.keyDown(pair, { key: "ArrowRight" });
  expect(scene).toHaveFocus();
});

it("shows a left-handed golfer from the front without changing the measurements", () => {
  const { container, rerender } = show();
  pinHand();
  rerender(<PairedView data={data} frame={1} position={1} />);
  // Solid focus marker minus the pinned one, in the Face-On and Down the Line panels.
  const travel = () => [...container.querySelectorAll('svg[role="img"]')].map((view) => {
    const [pinned, current] = [10, 7].map((r) => view.querySelector(`circle[r="${r}"]`)!);
    return Number(current.getAttribute("cx")) - Number(pinned.getAttribute("cx"));
  });
  const [along, across] = travel();
  expect(along).toBeGreaterThan(0);
  fireEvent.click(screen.getByRole("checkbox", { name: "Left-Handed" }));
  expect(travel()[0]).toBeCloseTo(-along);
  expect(travel()[1]).toBeCloseTo(across);
  expect(screen.getByText("← Along Target +")).toBeVisible();
  expect(screen.getByText("+1.000 m")).toBeVisible();
});

it("returns focus to Pin Frame when the pin is cleared", () => {
  show();
  pinHand();
  const clear = screen.getByRole("button", { name: "Clear Pin" });
  clear.focus();
  fireEvent.click(clear);
  expect(screen.getByRole("button", { name: "Pin Frame" })).toHaveFocus();
});

it("keeps the paired views and the pin when a phone is turned", () => {
  let phone = true;
  const turned = new Set<() => void>();
  vi.spyOn(window, "matchMedia").mockImplementation((query: string) => ({
    get matches() { return phone && query.includes("max-width"); },
    addEventListener: (_: string, listener: () => void) => turned.add(listener),
    removeEventListener: (_: string, listener: () => void) => turned.delete(listener),
  }) as never);
  render(<KinematicsViewer document={data} />);
  fireEvent.click(screen.getByRole("tab", { name: "Paired Views" }));
  pinHand();
  for (phone of [false, true]) {
    act(() => turned.forEach((listener) => listener()));
    expect(screen.getByRole("button", { name: "Clear Pin" })).toBeVisible();
    expect(screen.getByLabelText("Focus Joint")).toHaveValue("1");
  }
  expect(screen.getByRole("tab", { name: "Paired Views", selected: true })).toBeVisible();
});

it("projects optional guides through the selected marker and its pin in both orientations", () => {
  const { rerender } = show();
  pinHand();
  rerender(<PairedView data={data} frame={1} position={1} />);
  const guides = screen.getByRole("checkbox", { name: "Joint Guides" });
  expect(guides).not.toBeChecked();
  fireEvent.click(guides);
  for (const left of [false, true]) {
    if (left) fireEvent.click(screen.getByLabelText("Left-Handed"));
    for (const panel of screen.getAllByRole("img")) {
      const coordinates = (r: number) => {
        const marker = panel.querySelector(`circle[r="${r}"]`)!;
        return [marker.getAttribute("cx"), marker.getAttribute("cy")];
      };
      const [x, y] = coordinates(7);
      const [px, py] = coordinates(10);
      expect(panel.querySelector('[data-guide="cross"]')).toHaveAttribute("d", `M0 ${y}H400M${x} 0V320`);
      expect(panel.querySelector('[data-guide="change"]')).toHaveAttribute("d", `M${px} ${py}L${x} ${y}`);
      const spacing = panel.querySelector("pattern")!.getAttribute("width");
      expect(panel.querySelector('[data-guide="scale"]')?.getAttribute("d")).toContain("h" + spacing);
    }
  }
  fireEvent.click(screen.getByRole("button", { name: "Clear Pin" }));
  expect(document.querySelector('[data-guide="change"]')).toBeNull();
  expect(document.querySelectorAll('[data-guide="cross"]')).toHaveLength(2);
  fireEvent.click(guides);
  expect(document.querySelector("[data-guide]")).toBeNull();
});
