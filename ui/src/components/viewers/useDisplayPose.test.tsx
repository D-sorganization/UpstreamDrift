import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { KinematicsViewer } from "./KinematicsViewer";
import type { Point } from "./kinematicsDocument";

// jsdom has no WebGL: the stub records the joints the real scene would draw.
const drawn = vi.hoisted(() => vi.fn());
vi.mock("@/components/visualization/MocapSkeleton3D", () => ({
  default: ({ joints }: { joints: unknown }) => (
    <div data-testid="scene">{drawn(joints)}</div>
  ),
}));

const ORIGIN: Point = [0, 0, 0];
const LINK = {
  schema_version: "kinematics-3d/1",
  frame_rate_hz: 10,
  up_axis: "z",
  joints: [{ name: "Grip", parent: null }, { name: "Tip", parent: "Grip" }],
  frames: [[ORIGIN, [1, 0, 0]], [ORIGIN, [0, 0, 1]], [ORIGIN, [-1, 0, 0]]],
};
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const toggle = (name: string) => fireEvent.click(screen.getByLabelText(name));

/** Open `clip`, then stop `ms` after Play with arcs switched on. */
async function play(clip: object, ms: number) {
  const view = render(<KinematicsViewer document={clip} />);
  await screen.findByTestId("scene");
  vi.useFakeTimers();
  toggle("Smooth Motion");
  toggle("Segment Arcs");
  press("Play");
  act(() => vi.advanceTimersByTime(ms));
  return view;
}

beforeEach(() => void vi.spyOn(window, "matchMedia").mockImplementation(() => ({
  matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn(),
}) as never));
afterEach(() => {
  drawn.mockReset();
  vi.useRealTimers();
});

it("shows one arc in both views while the pin still reads the preceding sample", async () => {
  const { container } = await play({ ...LINK, frames: LINK.frames.slice(0, 2) }, 48);
  const [base, head] = drawn.mock.lastCall![0];
  const dx = (head.position[0] - base.position[0]) / 0.95;
  const dy = (head.position[1] - base.position[1]) / 0.95;
  expect(Math.hypot(dx, dy)).toBeCloseTo(1, 10);
  expect(dx).toBeGreaterThan(0);
  expect(dy).toBeGreaterThan(0);
  press("Paired Views");
  fireEvent.change(screen.getByLabelText("Focus Joint"), { target: { value: "1" } });
  press("Pin Frame");
  const focus = container.querySelector('circle[r="7"]');
  expect((Number(focus?.getAttribute("cx")) - 68) / 264).toBeCloseTo(dx, 10);
  expect((292 - Number(focus?.getAttribute("cy"))) / 264).toBeCloseTo(dy, 10);
  expect(screen.getAllByText("0.000 m")).toHaveLength(3);
  expect(screen.getByText(/Interpolated · Segment Arcs · Frame 1 → 2/)).toBeVisible();
  press("Pause");
  press("Next Frame");
  expect(screen.getByText("+1.000 m")).toBeVisible();
  expect(screen.getByText("−1.000 m")).toBeVisible();
});

it("names a straight fallback in both views", async () => {
  await play({ ...LINK, frames: [LINK.frames[0], LINK.frames[2]] }, 48);
  expect(screen.getByText(/^Interpolated .*Linear Fallback on 1 Link$/)).toBeVisible();
  press("Paired Views");
  expect(screen.getByText(/^Interpolated · Linear Fallback on 1 Link · Frame 1 → 2/)).toBeVisible();
  press("Pause");
  expect(screen.getByText(/^Recorded · Frame 1/)).toBeVisible();
});

it("rewinds an interpolated pose immediately on a shorter clip", async () => {
  const view = await play(LINK, 148);
  expect(screen.getByRole("img", { name: /Between Frames 2 and 3/ })).toBeVisible();
  view.rerender(<KinematicsViewer document={{ ...LINK, frames: [LINK.frames[0]] }} />);
  expect(screen.getByRole("img", { name: /Frame 1 of 1/ })).toBeVisible();
  expect(screen.getByRole("slider", { name: "Frame" })).toHaveValue("0");
});

it("draws the arc in the fixed camera while the pin and trail remain recorded", async () => {
  const { container } = await play({ ...LINK, frames: LINK.frames.slice(0, 2) }, 48);
  fireEvent.change(screen.getByLabelText("Camera"), { target: { value: "XZ" } });
  fireEvent.change(screen.getByLabelText("Trace Joint"), { target: { value: "1" } });
  press("Pin Pose");
  const tip = (radius: number) => container.querySelector(`circle[r="${radius}"]`)!;
  const x = (radius: number) => Number(tip(radius).getAttribute("cx"));
  expect(x(7)).toBeLessThan(x(10));
  expect(screen.getByTestId("joint-trail").getAttribute("points")).toBe(
    [tip(10).getAttribute("cx"), tip(10).getAttribute("cy")].join(","),
  );
  expect(screen.getByText("0.000 m")).toBeVisible();
  expect(screen.getByText(/Interpolated · Segment Arcs/)).toBeVisible();
  press("Pause");
  expect(x(7)).toBe(x(10));
});
