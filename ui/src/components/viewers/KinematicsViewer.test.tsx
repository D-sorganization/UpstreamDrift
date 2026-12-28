import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { KinematicsViewer } from "./KinematicsViewer";

// jsdom has no WebGL: the stub records the joints the real scene would draw.
const drawn = vi.hoisted(() => vi.fn());
const sceneProps = vi.hoisted(() => vi.fn());
vi.mock("@/components/visualization/MocapSkeleton3D", () => ({
  default: (props: { joints: unknown }) => (
    <div data-testid="scene">{drawn(props.joints)}{sceneProps(props)}</div>
  ),
}));

const HIP = { name: "Hip", parent: null };
const HEAD = { name: "Head", parent: "Hip" };
const HEIGHTS = [1, 1.5, 2];
const ORIGIN = [0, 0, 0];
const CLIP = {
  schema_version: "kinematics-3d/1",
  frame_rate_hz: 10,
  up_axis: "y",
  joints: [HIP, HEAD],
  frames: HEIGHTS.map((height) => [ORIGIN, [0, height, 0]]),
};

/** Make only the media query that contains `text` match; none by default. */
const matchMedia = (text = "none") =>
  vi.spyOn(window, "matchMedia").mockImplementation((query) => {
    const none = { addEventListener: vi.fn(), removeEventListener: vi.fn() };
    return { ...none, matches: query.includes(text) } as never;
  });
const press = (name: string) =>
  fireEvent.click(screen.getByRole("button", { name }));
const tab = (name: string) => screen.getByRole("tab", { name });
const slider = () => screen.getByRole("slider", { name: "Frame" });
const slide = (frame: number) =>
  fireEvent.change(slider(), { target: { value: frame - 1 } });
const row = (name: string) => screen.getByRole("row", { name });

/** After `ms`, the slider, scene and table must show `frame` (from 1). */
function expectFrame(frame: number, ms = 0) {
  if (ms) act(() => vi.advanceTimersByTime(ms));
  const height = HEIGHTS[frame - 1];
  const top = [0, expect.closeTo(height * 0.475, 6), 0];
  expect(slider()).toHaveValue(String(frame - 1));
  screen.getByRole("img", { name: `3D Skeleton: Frame ${frame} of 3` });
  expect(drawn).toHaveBeenLastCalledWith([
    { ...HIP, position: ORIGIN, confidence: 1 },
    { ...HEAD, position: top, confidence: 1 },
  ]);
  expect(row("Hip 0.000 0.000 0.000")).toBeVisible();
  expect(row(`Head 0.000 ${height.toFixed(3)} 0.000`)).toBeVisible();
}

async function show() {
  const view = render(<KinematicsViewer document={CLIP} />);
  await screen.findByTestId("scene");
  vi.useFakeTimers();
  return view;
}

beforeEach(() => void matchMedia());
afterEach(() => {
  drawn.mockReset();
  sceneProps.mockReset();
  vi.useRealTimers();
});

it("follows the slider and plays at the frame rate", async () => {
  const { rerender } = await show();
  expectFrame(1, 1000); // No autoplay.
  slide(3);
  expectFrame(3);
  expect(screen.getByText("Frame 3 of 3, 0.200 s")).toBeVisible();
  press("Play"); // Replays a finished clip from the start.
  expectFrame(1);
  expectFrame(2, 130);
  press("Pause");
  expectFrame(2, 1000);
  press("Play");
  expectFrame(3, 1000);
  press("Play");
  slide(2); // Scrubbing pauses.
  expectFrame(2, 1000);
  press("Play");
  rerender(<KinematicsViewer document={{ ...CLIP }} />); // A new clip rewinds.
  expectFrame(1, 1000);
});

it("steps one frame per press under reduced motion", async () => {
  matchMedia("prefers-reduced-motion: reduce");
  await show();
  for (const frame of [2, 3, 1]) {
    press("Next Frame");
    expectFrame(frame, 1000);
  }
});

it("switches keyboard-reachable tabs on a phone", async () => {
  matchMedia("max-width: 767px");
  await show();
  vi.useRealTimers();
  const user = userEvent.setup();
  expect(screen.getByRole("tabpanel", { name: "Scene" })).toBeVisible();
  expect(screen.queryByRole("table")).toBeNull();
  await user.tab();
  expect(tab("Scene")).toHaveFocus();
  expect(tab("Data")).toHaveAttribute("tabindex", "-1");
  await user.keyboard("{ArrowRight}");
  expect(tab("Data")).toHaveFocus();
  expect(screen.getByRole("tabpanel", { name: "Data" })).toBeVisible();
  press("Play");
  slide(3);
  expect(row("Head 0.000 2.000 0.000")).toBeVisible();
  await user.click(tab("Scene"));
  expect(screen.getByTestId("scene")).toBeVisible();
});

it("keeps the numbers when the scene cannot be drawn", async () => {
  vi.spyOn(console, "error").mockReturnValue();
  drawn.mockReturnValue({}); // React throws when it is given an object.
  render(<KinematicsViewer document={CLIP} />);
  expect(await screen.findByText("3D View Unavailable")).toBeVisible();
  expect(row("Head 0.000 1.000 0.000")).toBeVisible();
});

it.each([
  ["status", "No Motion to Display", { frames: [] }],
  ["status", "No Motion to Display", { joints: [], frames: [[]] }],
  ["alert", "frames[0][1]", { frames: [[[0, 0, 0], [0]]] }],
])("shows a %s and no controls: %s", (role, message, change) => {
  render(<KinematicsViewer document={{ ...CLIP, ...change }} />);
  expect(screen.getByRole(role)).toHaveTextContent(message);
  expect(screen.queryByRole("slider")).toBeNull();
});

const toggle = (name: string) =>
  fireEvent.click(screen.getByRole("checkbox", { name }));

it("holds the last selected frame for one sample, then repeats without blending the seam", async () => {
  await show();
  slide(2);
  press("Set Start");
  toggle("Repeat");
  toggle("Smooth Motion");
  press("Play");
  expectFrame(3, 155);
  act(() => vi.advanceTimersByTime(53));
  press("Pause");
  expectFrame(2);
  press("Reset Range");
  press("Previous Frame");
  expectFrame(1);
  press("Next Frame");
  expectFrame(2);
});

it("plays a quarter-speed estimate while retaining recorded joint values", async () => {
  await show();
  fireEvent.change(screen.getByRole("combobox", { name: "Speed" }), {
    target: { value: "0.25" },
  });
  toggle("Smooth Motion");
  press("Play");
  act(() => vi.advanceTimersByTime(200));
  const [, head] = drawn.mock.lastCall![0];
  expect(head.position[1]).toBeGreaterThan(0.57);
  expect(head.position[1]).toBeLessThan(0.61);
  expect(row("Head 0.000 1.000 0.000")).toBeVisible();
  expect(screen.getByText(/Interpolated Scene/)).toBeVisible();
  press("Pause");
  expectFrame(1, 1000);
});

it("keeps valid inclusive bounds and discards them on clip replacement", async () => {
  const { rerender } = await show();
  slide(2);
  press("Set End");
  expect(screen.getByRole("button", { name: "Set Start" })).toBeDisabled();
  press("Play");
  expectFrame(1);
  expectFrame(2, 200);
  expect(screen.getByRole("button", { name: "Play" })).toBeVisible();
  toggle("Repeat");
  rerender(<KinematicsViewer document={{ ...CLIP, frames: [CLIP.frames[0]] }} />);
  expect(slider()).toHaveValue("0");
  expect(screen.getByRole("button", { name: "Play" })).toBeDisabled();
  expect(screen.queryByRole("checkbox", { name: "Repeat" })).toBeNull();
});

it("steps inside a marked window without animation under reduced motion", async () => {
  matchMedia("prefers-reduced-motion: reduce");
  await show();
  slide(2);
  press("Set Start");
  press("Next Frame");
  expectFrame(3, 500);
  press("Next Frame");
  expectFrame(2, 500);
  expect(screen.queryByRole("checkbox", { name: "Smooth Motion" })).toBeNull();
});

it("coordinates marker focus, ribbon history, links and grid across both panels", async () => {
  const { rerender } = await show();
  const lastScene = () => sceneProps.mock.lastCall![0] as {
    showGrid: boolean;
    focusedMarkers: string[];
    extraLinks: [string, string][];
    trails: { name: string; points: number[][] }[];
  };
  expect(screen.getAllByRole("checkbox", { name: "Show Grid" })).toHaveLength(2);
  expect(lastScene()).toMatchObject({ showGrid: true, focusedMarkers: ["Hip", "Head"] });
  expect(lastScene().trails).toEqual([
    { name: "Hip", points: [[0, 0, 0]] },
    { name: "Head", points: [[0, expect.closeTo(0.475, 6), 0]] },
  ]);
  fireEvent.click(screen.getAllByRole("checkbox", { name: "Show Grid" })[1]); // Hide grid from Data panel.
  expect(lastScene().showGrid).toBe(false);
  expect(screen.getAllByRole("checkbox", { name: "Show Grid" })[0]).not.toBeChecked();
  press("Switch Focus");
  expect(screen.getByText(/Focus: Head/)).toBeVisible();
  expect(screen.getByText(/Neighbours: Hip/)).toBeVisible();
  press("Toggle Endpoint Link");
  expect(lastScene().extraLinks).toEqual([["Head", "Hip"]]);
  slide(3);
  expectFrame(3);
  expect(lastScene().trails[1].points).toHaveLength(3);
  expect(screen.getByText(/Focus: Head/)).toBeVisible();
  rerender(<KinematicsViewer document={CLIP} />);
  expect(screen.getByText(/Focus: Head/)).toBeVisible();
  expect(lastScene().showGrid).toBe(false);
  rerender(<KinematicsViewer document={{ ...CLIP }} />); // Replacement clears preferences.
  expectFrame(1);
  expect(lastScene()).toMatchObject({ showGrid: true, extraLinks: [], focusedMarkers: ["Hip", "Head"] });
  expect(screen.getByText(/Focus: Hip/)).toBeVisible();
});

it.each([
  ["first joint", ["LASI ", "Head"]],
  ["second joint", ["Hip", "LASI "]],
  ["names that differ only by padding", ["Hip", "Hip "]],
])("draws a clip with a space-padded name: %s", async (_case, names) => {
  const joints = names.map((name) => ({ name, parent: null }));
  render(<KinematicsViewer document={{ ...CLIP, joints }} />);
  await screen.findByTestId("scene");
  const { focusedMarkers, trails } = sceneProps.mock.lastCall![0];
  expect(focusedMarkers).toEqual(names);
  expect(trails.map((trail: { name: string }) => trail.name)).toEqual(names);
});

it.each([
  ["Start Marker", ["Hand ", "Head"]],
  ["End Marker", ["Hip", "Hand "]],
])("selects a later space-padded joint as %s", async (label, expected) => {
  const joints = [HIP, HEAD, { name: "Hand ", parent: "Head" }];
  const frames = CLIP.frames.map((frame) => [...frame, [1, 1, 0]]);
  render(<KinematicsViewer document={{ ...CLIP, joints, frames }} />);
  await screen.findByTestId("scene");
  fireEvent.change(screen.getByRole("combobox", { name: label }), { target: { value: "Hand " } });
  expect(sceneProps.mock.lastCall![0].focusedMarkers).toEqual(expected);
});

it("labels estimated poses separately from exact frames and exposes interval duration", async () => {
  await show();
  expect(screen.getByText("10 Hz")).toBeVisible();
  expect(screen.getByText("200 ms")).toBeVisible();
  slide(2);
  press("Set End");
  expect(screen.getByText("100 ms")).toBeVisible();
  press("Play");
  expectFrame(1);
  toggle("Smooth Motion");
  act(() => vi.advanceTimersByTime(50));
  expect(screen.getByRole("img", { name: /Between Frames 1 and 2/ })).toBeVisible();
  press("Pause");
  expectFrame(1);
});
