import { fireEvent, render, screen } from "@testing-library/react";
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
