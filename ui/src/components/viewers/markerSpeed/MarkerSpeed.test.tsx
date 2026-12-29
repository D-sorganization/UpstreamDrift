import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import type { KinematicsDocument } from "../kinematicsDocument";
import { MarkerSpeed } from "./MarkerSpeed";

const data: KinematicsDocument = {
  schema_version: "kinematics-3d/1", frame_rate_hz: 2, up_axis: "y",
  joints: [{ name: "Hand", parent: null }, { name: "Head", parent: "Hand" }],
  frames: [
    [[0, 0, 0], [0, 1, 0]],
    [[0, 0, 1], [0, 2, 0]],
    [[0, 0, 3], [0, 2, 0]],
  ],
};

it("links measured speed, 3D motion and keyboard seeking without extrapolating", async () => {
  const seek = vi.fn();
  const user = userEvent.setup();
  const props = { data, frame: 0, start: 0, end: 2, seek };
  const { rerender } = render(<MarkerSpeed {...props} />);
  await user.click(screen.getByRole("button", { name: "Marker Speed" }));
  expect(screen.getByText("No preceding interval")).toBeVisible();
  expect(screen.getByRole("img", { name: /Hand trajectory/ })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Go to Fastest Interval" }));
  expect(seek).toHaveBeenCalledWith(2);
  rerender(<MarkerSpeed {...props} frame={2} />);
  expect(screen.getByText("Frames 2–3 · 4.00 m/s")).toBeVisible();
  await user.selectOptions(screen.getByLabelText("Path Axis"), "2");
  await user.selectOptions(screen.getByLabelText("Speed Units"), "imperial");
  expect(screen.getByText("Frames 2–3 · 8.95 mph")).toBeVisible();
  const slider = screen.getByRole("slider", { name: "Path Frame" });
  fireEvent.change(slider, { target: { value: "1" } });
  expect(seek).toHaveBeenLastCalledWith(1);
  expect(slider).toHaveAttribute("max", "2");
});

it("resets marker selection when the clip changes", async () => {
  const user = userEvent.setup();
  const props = { data, frame: 1, start: 0, end: 2, seek: vi.fn() };
  const { rerender } = render(<MarkerSpeed {...props} />);
  await user.click(screen.getByRole("button", { name: "Marker Speed" }));
  await user.selectOptions(screen.getByLabelText("Speed Marker"), "1");
  expect(screen.getByRole("img", { name: /Head trajectory/ })).toBeVisible();
  rerender(<MarkerSpeed {...props} data={{ ...data }} />);
  expect(screen.getByLabelText("Speed Marker")).toHaveValue("0");
});
