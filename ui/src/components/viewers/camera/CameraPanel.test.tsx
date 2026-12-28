import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Vector3 } from "three";
import { expect, it, vi } from "vitest";
import { CameraPanel } from "./CameraPanel";
import { applyView, snapshot } from "./viewpoint";

function controls() {
  const position = new Vector3(1.6, 1.2, 1.6);
  const target = new Vector3();
  return {
    object: { position, zoom: 1, updateProjectionMatrix: vi.fn() },
    target,
    enableDamping: true,
    update: vi.fn(),
    reset: vi.fn(() => {
      position.set(1.6, 1.2, 1.6);
      target.set(0, 0, 0);
    }),
  };
}

it("drains pending motion before recall and preserves the saved copy", () => {
  const orbit = controls();
  orbit.object.zoom = 1.2;
  orbit.target.set(1, 2, 3);
  const saved = snapshot(orbit);
  orbit.object.position.set(9, 8, 7);
  orbit.object.zoom = 2;
  orbit.target.set(0, 1, 0);
  orbit.update.mockImplementationOnce(() => {
    expect(orbit.enableDamping).toBe(false);
    orbit.object.position.x += 0.1;
  });
  applyView(orbit, saved);
  expect(orbit.enableDamping).toBe(true);
  expect(orbit.object.position.toArray()).toEqual([1.6, 1.2, 1.6]);
  expect(orbit.target.toArray()).toEqual([1, 2, 3]);
  expect(orbit.object.zoom).toBe(1.2);
  expect(orbit.object.updateProjectionMatrix).toHaveBeenCalledOnce();
  orbit.target.set(6, 5, 4);
  applyView(orbit, saved);
  expect(orbit.target.toArray()).toEqual([1, 2, 3]);
});

it("restores the damping setting on failure and rejects non-finite views", () => {
  const orbit = controls();
  orbit.update.mockImplementationOnce(() => { throw new Error("Unavailable"); });
  expect(() => applyView(orbit, null)).toThrow("Unavailable");
  expect(orbit.enableDamping).toBe(true);
  orbit.target.set(NaN, 0, 1);
  expect(() => snapshot(orbit)).toThrow(RangeError);
});

const button = (name: string) => screen.getByRole("button", { name });

it("switches between independent views by keyboard and clears them on replacement", async () => {
  const orbit = controls();
  const user = userEvent.setup();
  const clip = {};
  const { rerender } = render(<CameraPanel orbit={orbit} clip={clip} />);
  expect(button("Recall A")).toBeDisabled();
  await user.tab();
  await user.keyboard("{Enter}");
  expect(button("Recall A")).toBeEnabled();
  orbit.object.position.set(2, 3, 4);
  fireEvent.click(button("Save B"));
  fireEvent.click(button("Recall A"));
  expect(orbit.object.position.x).toBe(1.6);
  fireEvent.click(button("Recall B"));
  expect(orbit.object.position.x).toBe(2);
  fireEvent.click(button("Reset Camera"));
  expect(orbit.object.position.x).toBe(1.6);
  rerender(<CameraPanel orbit={orbit} clip={clip} />);
  expect(button("Recall B")).toBeEnabled();
  rerender(<CameraPanel orbit={orbit} clip={{}} />);
  expect(button("Recall A")).toBeDisabled();
  expect(button("Recall B")).toBeDisabled();
});

it("keeps both views when a rotated phone or the Data tab remounts the scene", () => {
  const clip = {};
  const first = render(<CameraPanel orbit={controls()} clip={clip} />);
  fireEvent.click(button("Save A"));
  first.unmount();
  const orbit = controls();
  orbit.object.position.set(5, 5, 5);
  const second = render(<CameraPanel orbit={orbit} clip={clip} />);
  expect(button("Recall B")).toBeDisabled();
  fireEvent.click(button("Recall A"));
  expect(orbit.object.position.toArray()).toEqual([1.6, 1.2, 1.6]);
  second.unmount();
  render(<CameraPanel orbit={orbit} clip={{}} />);
  expect(button("Recall A")).toBeDisabled();
});
