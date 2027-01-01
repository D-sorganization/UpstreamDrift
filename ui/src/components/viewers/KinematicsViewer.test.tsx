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

it("pins a joint in a fixed plane and recomputes the trail on a backward seek", async () => {
  const { rerender } = await show();
  const choose = (name: string, value: string) =>
    fireEvent.change(screen.getByRole("combobox", { name }), { target: { value } });
  choose("Camera", "XY");
  choose("Trace Joint", "1");
  choose("Trail Length", "100");
  press("Pin Pose");
  slide(3);
  expect(screen.getByText("1.000 m")).toBeVisible();
  expect(screen.getByText("+200.0 ms")).toBeVisible();
  expect(screen.getByText("Y +1.000 m")).toBeVisible();
  const path = () => screen.getByTestId("joint-trail").getAttribute("points");
  const third = path();
  slide(2);
  expect(path()).not.toBe(third);
  expect(screen.getByText("0.500 m")).toBeVisible();
  choose("Camera", "ZX");
  expect(screen.getByText("0.500 m")).toBeVisible();
  press("Go to Pin");
  expect(slider()).toHaveValue("0");
  expect(screen.getByText("0.000 m")).toBeVisible();
  press("Clear Pin");
  expect(screen.queryByText("0.000 m")).toBeNull();
  press("Pin Pose");
  rerender(<KinematicsViewer document={{ ...CLIP, frames: CLIP.frames.slice(0, 1) }} />);
  expect(screen.queryByText("Clear Pin")).toBeNull();
  expect(slider()).toHaveValue("0");
});

it("keeps the pinned pose when switching phone tabs or temporarily orbiting", async () => {
  matchMedia("max-width");
  await show();
  const camera = (value: string) =>
    fireEvent.change(screen.getByRole("combobox", { name: "Camera" }), { target: { value } });
  camera("ZY");
  slide(2);
  press("Pin Pose");
  fireEvent.click(tab("Data"));
  slide(1);
  fireEvent.click(tab("Scene"));
  camera("orbit");
  expect(screen.getByTestId("scene")).toBeVisible();
  camera("XY");
  expect(screen.getByText("-100.0 ms")).toBeVisible();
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

it("keeps segment arcs optional and draws estimates without changing the table", async () => {
  const clip = { ...CLIP, frames: [[ORIGIN, [1, 0, 0]], [ORIGIN, [0, 1, 0]]] };
  const view = render(<KinematicsViewer document={clip} />);
  await screen.findByTestId("scene");
  vi.useFakeTimers();
  expect(screen.queryByLabelText("Segment Arcs")).toBeNull();
  toggle("Smooth Motion");
  toggle("Segment Arcs");
  press("Play");
  act(() => vi.advanceTimersByTime(52));
  const [base, head] = drawn.mock.lastCall![0];
  expect(head.position[1]).toBeGreaterThan(0.5);
  expect(Math.hypot(...head.position.map((n: number, i: number) => n - base.position[i]))).toBeCloseTo(0.95, 9);
  expect(row("Head 1.000 0.000 0.000")).toBeVisible();
  press("Pause");
  expect(screen.getByRole("img", { name: "3D Skeleton: Frame 1 of 2" })).toBeVisible();
  view.rerender(<KinematicsViewer document={CLIP} />);
  toggle("Smooth Motion");
  expect(screen.getByLabelText("Segment Arcs")).not.toBeChecked();
  const loose = { ...CLIP, joints: [HIP, { ...HEAD, parent: null }] };
  view.rerender(<KinematicsViewer document={loose} />);
  toggle("Smooth Motion"); // Markers without links have no segment to turn.
  expect(screen.queryByLabelText("Segment Arcs")).toBeNull();
});

it("counts the links it had to draw straight", async () => {
  const frames = [[ORIGIN, [1, 0, 0]], [ORIGIN, [-1, 0, 0]]];
  render(<KinematicsViewer document={{ ...CLIP, frames }} />);
  await screen.findByTestId("scene");
  vi.useFakeTimers();
  toggle("Smooth Motion");
  toggle("Segment Arcs");
  press("Play");
  act(() => vi.advanceTimersByTime(52));
  expect(screen.getByText(/Linear Fallback on 1 Link$/)).toBeVisible();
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

it("keeps the swing ribbon on recorded frames, honors loops and clears on replacement", async () => {
  const { rerender } = await show();
  expect(screen.queryByLabelText("First Marker")).toBeNull();
  press("Swing Ribbon");
  expect(screen.getByLabelText("First Marker")).toHaveValue("0");
  expect(screen.getByLabelText("Second Marker")).toHaveValue("1");
  expect(screen.getByLabelText("Show Floor Grid")).not.toBeChecked();
  toggle("Show Floor Grid");
  fireEvent.change(screen.getByLabelText("Crossbars"), { target: { value: "5" } });
  expect(screen.getByText("Every 5 frames · 500 ms")).toBeVisible();
  slide(3);
  expect(screen.getByText(/Recorded span · 1–3 · 200 ms/)).toBeVisible();
  fireEvent.change(screen.getByLabelText("Ribbon History"), { target: { value: "100" } });
  expect(screen.getByText(/Recorded span · 2–3 · 100 ms/)).toBeVisible();
  fireEvent.change(screen.getByLabelText("First Marker"), { target: { value: "1" } });
  expect(screen.getByLabelText("Second Marker")).toHaveValue("0");
  slide(2);
  press("Set Start");
  expect(screen.getByText(/One sample/)).toBeVisible();
  toggle("Smooth Motion");
  press("Play");
  act(() => vi.advanceTimersByTime(50));
  expect(screen.getByText(/One sample/)).toBeVisible();
  press("Pause");
  rerender(<KinematicsViewer document={{ ...CLIP, frame_rate_hz: 20 }} />);
  expect(screen.queryByLabelText("First Marker")).toBeNull();
});

it("marks zero, seeks recorded offsets and clears the ruler with the clip", async () => {
  const view = await show();
  slide(2);
  press("Pin Time Ruler");
  const input = () => screen.getByLabelText("Offset (ms)");
  const fill = (value: string) => fireEvent.change(input(), { target: { value } });
  expect(screen.getByText("Zero at Frame 2")).toBeVisible();
  fill("-50");
  fireEvent.keyDown(input(), { key: "Enter" });
  expectFrame(1);
  expect(screen.getByText("Now −100 ms")).toBeVisible();
  press("Set Zero Here");
  expect(input()).toHaveValue(null);
  slide(2);
  press("Set Start");
  expect(screen.getByText(/Zero outside range/)).toBeVisible();
  fill("99");
  press("Go to Offset");
  expect(screen.getByRole("alert")).toHaveTextContent(/outside/i);
  expect(slider()).toHaveAttribute("min", "1");
  expectFrame(2);
  fill("151");
  press("Go to Offset");
  expectFrame(3);
  expect(screen.getByText("Now +200 ms")).toBeVisible();
  view.rerender(<KinematicsViewer document={{ ...CLIP }} />);
  expect(screen.queryByLabelText("Offset (ms)")).toBeNull();
  expectFrame(1);
});

it("retains marker styling across seeks and resets it for a replacement recording", async () => {
  const { rerender } = await show();
  press("Marker Styling");
  const select = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  select("Marker Size", "0.4");
  select("Link Weight", "4");
  select("Focus Marker", "Head");
  toggle("Floor and Axes");
  expect(screen.getByText("Connected to Hip")).toBeVisible();
  slide(2);
  expectFrame(2);
  press("Marker Styling");
  expect(screen.queryByLabelText("Focus Marker")).toBeNull();
  press("Marker Styling");
  expect(screen.getByLabelText("Focus Marker")).toHaveValue("Head");
  expect(screen.getByLabelText("Marker Size")).toHaveValue("0.4");
  press("Reset Styling");
  expect(screen.getByRole("checkbox", { name: "Floor and Axes" })).toBeChecked();
  expect(screen.getByLabelText("Marker Size")).toHaveValue("1");
  expect(screen.getByLabelText("Link Weight")).toHaveValue("2");
  expect(screen.getByLabelText("Focus Marker")).toHaveValue("");
  select("Focus Marker", "Hip");
  rerender(<KinematicsViewer document={{ ...CLIP, frame_rate_hz: 20 }} />);
  press("Marker Styling");
  expect(screen.getByLabelText("Focus Marker")).toHaveValue("");
});

it("focuses either ribbon marker from the ribbon tools", async () => {
  await show();
  const field = (name: string) => screen.getByLabelText(name);
  const set = (name: string, value: string) =>
    fireEvent.change(field(name), { target: { value } });
  slide(2);
  press("Swing Ribbon");
  set("Crossbars", "1");
  press("Focus Second Marker");
  expect(field("Focus Marker")).toHaveValue("Head");
  expect(screen.getByText("Connected to Hip")).toBeVisible();
  press("Focus First Marker");
  expect(field("Focus Marker")).toHaveValue("Hip");
  expect(field("Crossbars")).toHaveValue("1");
  expect(screen.getByText(/Recorded span · 1–2/)).toBeVisible();
  expectFrame(2);
});

it("updates focused marker neighbors when visual links are edited", async () => {
  await show();
  press("Marker Styling");
  const select = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  select("Focus Marker", "Head");
  expect(screen.getByText("Connected to Hip")).toBeVisible();
  press("Marker Links");
  select("From Marker", "Head");
  select("Connect To", "");
  expect(screen.getByText("No direct links")).toBeVisible();
  press("Undo Link Edit");
  expect(screen.getByText("Connected to Hip")).toBeVisible();
});

it("edits visual links only and keeps the active review interval", async () => {
  const { rerender } = await show();
  slide(2);
  press("Set Start");
  press("Marker Links");
  const select = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  select("Connect To", "Head");
  expect(screen.getByRole("alert")).toHaveTextContent(/cycle/);
  expectFrame(2);
  select("From Marker", "Head");
  select("Connect To", "");
  expect(drawn.mock.lastCall?.[0][1].parent).toBeNull();
  expect(screen.getByText("0 links")).toBeVisible();
  expect(HEAD.parent).toBe("Hip");
  press("Undo Link Edit");
  expectFrame(2);
  expect(slider()).toHaveAttribute("min", "1");
  select("Connect To", "");
  press("Restore Original Links");
  expectFrame(2);
  select("Connect To", "");
  rerender(<KinematicsViewer document={{ ...CLIP }} />);
  expectFrame(1);
  expect(screen.getByRole("button", { name: "Marker Links" })).toHaveAttribute("aria-expanded", "false");
});

it("ignores a late template read after the recording changes", async () => {
  const { rerender } = await show();
  press("Marker Links");
  let finish!: (value: string) => void;
  const pending = new Promise<string>((resolve) => { finish = resolve; });
  const file = { size: 120, text: () => pending };
  fireEvent.change(screen.getByLabelText("Load Link Template"), { target: { files: [file] } });
  rerender(<KinematicsViewer document={{ ...CLIP }} />);
  await act(async () => {
    finish(JSON.stringify({ schema_version: "marker-links/1", joints: [HIP, { ...HEAD, parent: null }] }));
    await pending;
  });
  expectFrame(1);
});

it("links plane inspection to the existing playback range and pauses on seek", () => {
  matchMedia();
  const points = [[1,1,0.1],[1,-1,-0.1],[-1,-1,0.1],[-1,1,-0.1]];
  render(<KinematicsViewer document={{ ...CLIP, joints: [HIP], frames: points.map(p => [p]), up_axis: "z" }} />);
  fireEvent.click(screen.getByRole("button", { name: "Inspect path plane" }));
  expect(screen.getByText(/Hip · Frames 1–4/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Play" }));
  fireEvent.change(screen.getByLabelText("Distance plot frame"), { target: { value: "2" } });
  expect(screen.getByRole("button", { name: "Play" })).toBeVisible();
  expect(screen.getByLabelText("Frame")).toHaveValue("1");
  fireEvent.click(screen.getByRole("button", { name: "Set Start" }));
  expect(screen.getByText(/Hip · Frames 2–4/)).toBeVisible();
});

function chooseDirection(value: string) {
  fireEvent.change(screen.getByRole("combobox", { name: "Playback Direction" }), {
    target: { value },
  });
}

it("starts reverse at the marked end and stops on the marked start", async () => {
  const view = await show();
  slide(2);
  press("Set Start");
  chooseDirection("Reverse");
  press("Play");
  expectFrame(3, 60);
  expectFrame(2, 90);
  expect(screen.getByRole("button", { name: "Play" })).toBeVisible();
  press("Next Frame");
  expectFrame(3);
  view.rerender(<KinematicsViewer document={{ ...CLIP }} />);
  expect(screen.getByLabelText("Playback Direction")).toHaveValue("Forward");
  expectFrame(1);
});

it("preserves the return direction across a pause and speed change", async () => {
  await show();
  chooseDirection("Out and Back");
  press("Play");
  expectFrame(3, 225);
  expectFrame(2, 100);
  press("Pause");
  expectFrame(2, 100);
  press("Play");
  fireEvent.change(screen.getByLabelText("Speed"), { target: { value: "0.5" } });
  expectFrame(2, 125);
  expectFrame(1, 125);
  expect(screen.getByRole("button", { name: "Play" })).toBeVisible();
});

it.each([
  { start: 1, elapsed: 350, edit: "speed" },
  { start: 2, elapsed: 130, edit: "speed" },
  { start: 2, elapsed: 130, edit: "smoothing" },
])("finishes the return to frame $start after changing $edit", async ({ start, elapsed, edit }) => {
  await show();
  if (start !== 1) {
    slide(start);
    press("Set Start");
  }
  chooseDirection("Out and Back");
  toggle("Smooth Motion");
  press("Play");
  act(() => vi.advanceTimersByTime(elapsed));
  expect(screen.getByText(/Interpolated Scene/)).toBeVisible();
  expect(slider()).toHaveValue(String(start - 1));
  if (edit === "speed") {
    fireEvent.change(screen.getByLabelText("Speed"), { target: { value: "0.5" } });
  } else {
    toggle("Smooth Motion");
  }
  expectFrame(start, 80);
  expect(screen.getByRole("button", { name: "Play" })).toBeVisible();
});

it("starts a fresh pass after pausing on the first recorded sample", async () => {
  await show();
  chooseDirection("Out and Back");
  toggle("Smooth Motion");
  press("Play");
  act(() => vi.advanceTimersByTime(350));
  press("Pause");
  expectFrame(1);
  press("Play");
  act(() => vi.advanceTimersByTime(120));
  press("Pause");
  expectFrame(2);
});

it("keeps reduced motion on manual steps", async () => {
  matchMedia("prefers-reduced-motion: reduce");
  await show();
  expect(screen.queryByLabelText("Playback Direction")).toBeNull();
  press("Next Frame");
  expectFrame(2, 500);
});
const arm = {
  ...CLIP,
  joints: [HIP, HEAD, { name: "Tip", parent: null }],
  frames: [[-1, 0, 0], [0, 0, 0], [0, 0, 2], [0, 0, 3]]
    .map((tip) => [[1, 0, 0], ORIGIN, tip]),
};

it("supports every vertex, pins a recorded angle and resets it with the clip", async () => {
  const view = render(<KinematicsViewer document={arm} />);
  await screen.findByTestId("scene");
  press("Marker Angle");
  expect(screen.getByText("180.0°")).toBeVisible();
  press("Pin Angle");
  slide(2);
  expect(screen.getByText("Undefined")).toBeVisible();
  expect(screen.getByRole("button", { name: "Pin Angle" })).toHaveAttribute("aria-disabled", "true");
  expect(screen.getByRole("img", { name: /Angle trace/ }).querySelector("path")?.getAttribute("d")?.match(/M/g)).toHaveLength(2);
  press("Go to Minimum");
  expect(slider()).toHaveValue("2");
  expect(screen.getByText("−90.0° from frame 1")).toBeVisible();
  fireEvent.change(screen.getByLabelText("Angle Convention"), { target: { value: "bend" } });
  expect(screen.getByText("+90.0° from frame 1")).toBeVisible();
  press("Set Start");
  press("Next Frame");
  press("Go to Minimum");
  expect(slider()).toHaveValue("2");
  fireEvent.change(screen.getByLabelText("Angle Vertex"), { target: { value: "0" } });
  expect(screen.getByLabelText("First Point")).toHaveValue("1");
  expect(screen.queryByText(/from frame 1/)).toBeNull();
  view.rerender(<KinematicsViewer document={{ ...arm, frames: [arm.frames[0]] }} />);
  expect(screen.queryByLabelText("Angle Vertex")).toBeNull();
  press("Marker Angle");
  expect(screen.getByLabelText("Angle Vertex")).toHaveValue("1");
  expect(screen.getByRole("button", { name: "Go to Maximum" })).toBeDisabled();
  view.rerender(<KinematicsViewer document={CLIP} />);
  expect(screen.queryByRole("button", { name: "Marker Angle" })).toBeNull();
});

it("keeps measured angles on the recorded frame while the scene interpolates", async () => {
  render(<KinematicsViewer document={arm} />);
  await screen.findByTestId("scene");
  vi.useFakeTimers();
  press("Marker Angle");
  toggle("Smooth Motion");
  press("Play");
  act(() => vi.advanceTimersByTime(64));
  expect(screen.getByText("180.0°")).toBeVisible();
  act(() => vi.advanceTimersByTime(64));
  expect(screen.getByText("Undefined")).toBeVisible();
});

it("retains the chosen measurement while switching tools", async () => {
  render(<KinematicsViewer document={arm} />);
  await screen.findByTestId("scene");
  press("Marker Angle");
  press("Pin Angle");
  press("Marker Angle");
  slide(3);
  press("Marker Angle");
  expect(screen.getByText("−90.0° from frame 1")).toBeVisible();
  press("Clear Angle Pin");
  expect(screen.queryByText(/from frame 1/)).toBeNull();
});

it("leaves an all-gap trace empty and disables both jumps", async () => {
  render(<KinematicsViewer document={{ ...arm, frames: [arm.frames[1]] }} />);
  await screen.findByTestId("scene");
  press("Marker Angle");
  expect(screen.getByText("1 undefined")).toBeVisible();
  expect(screen.getByRole("button", { name: "Go to Minimum" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Go to Maximum" })).toBeDisabled();
});

it("keeps keyboard focus after an angle jump, on a gap and after clearing the pin", async () => {
  render(<KinematicsViewer document={arm} />);
  await screen.findByTestId("scene");
  press("Marker Angle");
  const button = (name: string) => screen.getByRole("button", { name });
  button("Go to Minimum").focus();
  press("Go to Minimum");
  expect(slider()).toHaveValue("2");
  expect(button("Go to Minimum")).toHaveFocus();
  expect(button("Go to Minimum")).toBeEnabled();
  expect(button("Go to Minimum")).toHaveAttribute("aria-disabled", "true");
  slide(2);
  press("Pin Angle"); // A gap has nothing to pin.
  expect(screen.queryByRole("button", { name: "Clear Angle Pin" })).toBeNull();
  slide(1);
  press("Pin Angle");
  button("Clear Angle Pin").focus();
  press("Clear Angle Pin");
  expect(button("Pin Angle")).toHaveFocus();
});

it("coordinates ribbon focus with link edits and the shared floor", async () => {
  const { rerender } = await show();
  const field = (name: string) => screen.getByLabelText(name);
  const set = (name: string, value: string) =>
    fireEvent.change(field(name), { target: { value } });
  slide(2);
  press("Swing Ribbon");
  set("Crossbars", "1");
  press("Focus Second Marker");
  expect(field("Focus Marker")).toHaveValue("Head");
  expect(screen.getByText("Connected to Hip")).toBeVisible();
  expect(field("Floor and Axes")).not.toBeChecked();
  toggle("Show Floor Grid");
  expect(field("Floor and Axes")).toBeChecked();
  set("Link Weight", "3");
  press("Marker Links");
  set("From Marker", "Head");
  set("Connect To", "");
  expect(screen.getByText("No direct links")).toBeVisible();
  press("Undo Link Edit");
  expect(screen.getByText("Connected to Hip")).toBeVisible();
  press("Focus First Marker");
  expect(field("Focus Marker")).toHaveValue("Hip");
  expect(field("Link Weight")).toHaveValue("3");
  expect(field("Crossbars")).toHaveValue("1");
  expect(screen.getByText(/Recorded span · 1–2/)).toBeVisible();
  toggle("Floor and Axes");
  expect(field("Show Floor Grid")).not.toBeChecked();
  press("Swing Ribbon");
  expect(field("Floor and Axes")).not.toBeChecked();
  expectFrame(2);
  rerender(<KinematicsViewer document={{ ...CLIP }} />);
  press("Marker Styling");
  expect(field("Floor and Axes")).toBeChecked();
  expect(field("Focus Marker")).toHaveValue("");
  expectFrame(1);
});

it("shares every floor control and restores the floor on reset with the ribbon open", async () => {
  await show();
  press("Swing Ribbon");
  press("Marker Styling");
  const floorControls = () => [
    ...screen.getAllByRole("checkbox", { name: "Show Grid" }),
    screen.getByLabelText("Floor and Axes"),
    screen.getByLabelText("Show Floor Grid"),
  ];
  const expectFloor = (visible: boolean) => {
    for (const control of floorControls()) {
      if (visible) expect(control).toBeChecked();
      else expect(control).not.toBeChecked();
    }
    const props = sceneProps.mock.lastCall![0];
    expect(props.showGrid).toBe(visible);
    expect(props.look.grid).toBe(visible);
  };
  expectFloor(false);
  for (let i = 0; i < 4; i++) {
    fireEvent.click(floorControls()[i]);
    expectFloor(true);
    fireEvent.click(floorControls()[i]);
    expectFloor(false);
  }
  press("Reset Styling");
  expectFloor(true);
  press("Swing Ribbon");
  press("Swing Ribbon");
  expectFloor(true);
});

it("updates fixed-plane links while keeping the recorded pin and frame", async () => {
  await show();
  fireEvent.change(screen.getByLabelText("Camera"), { target: { value: "XY" } });
  fireEvent.change(screen.getByLabelText("Trace Joint"), { target: { value: "1" } });
  press("Pin Pose");
  slide(2);
  press("Marker Links");
  fireEvent.change(screen.getByLabelText("From Marker"), { target: { value: "Head" } });
  const projection = () => screen.getByRole("img", { name: /XY projection of frame 2/ });
  const segments = () => [...projection().querySelectorAll("g > path[fill='none']")];
  for (const parent of ["", "Hip"]) {
    fireEvent.change(screen.getByLabelText("Connect To"), { target: { value: parent } });
    expect(segments()).toHaveLength(2);
    for (const path of segments()) {
      if (parent) expect(path.getAttribute("d")).toContain("L");
      else expect(path).toHaveAttribute("d", "");
    }
    expect(projection()).toHaveAttribute("aria-label", expect.stringContaining("Pinned frame 1"));
    expect(slider()).toHaveValue("1");
    expect(screen.getByText("0.500 m")).toBeVisible();
  }
});

it("keeps the pin, sheet and interval readings stable as a connection changes", async () => {
  await show();
  const select = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  press("Paired Views");
  select("Focus Joint", "1");
  press("Pin Frame");
  slide(2);
  press("Position Sheet");
  press("Mark Position");
  press("Marker Speed");
  select("Speed Marker", "1");
  select("Speed Units", "metric");
  press("Marker Links");
  select("From Marker", "Head");
  const face = () => screen.getByRole("img", { name: "Face-On · Head" });
  const marked = () => screen.getByRole("button", { name: /^P1 .*Frame 2$/ });
  for (const parent of ["", "Hip"]) {
    select("Connect To", parent);
    expect(face().querySelectorAll("line")).toHaveLength(parent ? 2 : 0);
    expect(marked().querySelectorAll("line")).toHaveLength(parent ? 1 : 0);
    expect(screen.getByText("Head · Recorded Frame 2 minus Frame 1")).toBeVisible();
    expect(screen.getByText("Frames 1–2 · 5.00 m/s")).toBeVisible();
  }
});

it("keeps the measured speed and original arc with a hidden segment", async () => {
  const clip = {
    ...CLIP, up_axis: "z", frame_rate_hz: 2,
    frames: [[ORIGIN, [1, 0, 0]], [ORIGIN, [0, 0, 1]]],
  };
  render(<KinematicsViewer document={clip} />);
  await screen.findByTestId("scene");
  vi.useFakeTimers();
  press("Marker Speed");
  const choose = (label: string, value: string) =>
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  choose("Speed Marker", "1");
  choose("Speed Units", "metric");
  press("Marker Links");
  choose("From Marker", "Head");
  choose("Connect To", "");
  toggle("Smooth Motion");
  toggle("Segment Arcs");
  press("Play");
  act(() => vi.advanceTimersByTime(240));
  const [base, tip] = drawn.mock.lastCall![0];
  expect(tip.parent).toBeNull();
  const dx = tip.position[0] - base.position[0];
  const dy = tip.position[1] - base.position[1];
  expect(dx).toBeGreaterThan(0.5);
  expect(dy).toBeGreaterThan(0.5);
  expect(Math.hypot(dx, dy)).toBeCloseTo(0.95, 10);
  press("Go to Fastest Interval");
  expect(screen.getByText("Frames 1–2 · 2.83 m/s")).toBeVisible();
  expect(screen.getByRole("button", { name: "Play" })).toBeVisible();
});

it("keeps a chronological zero and speed reading during reverse segment playback", async () => {
  await show();
  slide(2);
  press("Pin Time Ruler");
  press("Marker Speed");
  fireEvent.change(screen.getByLabelText("Speed Marker"), { target: { value: "1" } });
  fireEvent.change(screen.getByLabelText("Speed Units"), { target: { value: "metric" } });
  fireEvent.change(screen.getByLabelText("Playback Direction"), { target: { value: "Reverse" } });
  toggle("Smooth Motion");
  toggle("Segment Arcs");
  slide(3);
  expect(screen.getByText("Now +100 ms")).toBeVisible();
  press("Play");
  act(() => vi.advanceTimersByTime(50));
  expect(screen.getByText("Now 0 ms")).toBeVisible();
  expect(screen.getByText("Frames 1–2 · 5.00 m/s")).toBeVisible();
  expect(screen.getByRole("img", { name: /Between Frames 2 and 3/ })).toBeVisible();
  press("Pause");
  expectFrame(2);
  fireEvent.change(screen.getByLabelText("Offset (ms)"), { target: { value: "-100" } });
  press("Go to Offset");
  expectFrame(1);
  expect(screen.getByText("No preceding interval")).toBeVisible();
});

it("holds an angle pin when the time ruler jumps through a projection change", async () => {
  const data = {
    ...CLIP, joints: [HIP, HEAD, { name: "Tip", parent: null }],
    frames: [[-1, 0, 0], [0, 0, 1], [1, 0, 1]].map(p => [[1, 0, 0], ORIGIN, p]),
  };
  render(<KinematicsViewer document={data} />);
  await screen.findByTestId("scene");
  press("Marker Angle");
  press("Pin Angle");
  press("Pin Time Ruler");
  press("Paired Views");
  fireEvent.change(screen.getByLabelText("Offset (ms)"), { target: { value: "100" } });
  press("Go to Offset");
  expect(screen.getByText("−90.0° from frame 1")).toBeVisible();
  press("Go to Minimum");
  expect(screen.getByText("Now +200 ms")).toBeVisible();
  expect(screen.getByText("−135.0° from frame 1")).toBeVisible();
});
