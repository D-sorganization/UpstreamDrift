import { fireEvent, render, screen } from "@testing-library/react";
import { useEffect } from "react";
import { Vector3 } from "three";
import { expect, it, vi } from "vitest";
import { KinematicsViewer } from "../KinematicsViewer";
import { useReplayOrbit } from "./viewpoint";

const orbit = {
  object: { position: new Vector3(2, 1, 2), fov: 50, aspect: 1 },
  target: new Vector3(),
  enableDamping: true,
  update: vi.fn(),
  reset: vi.fn(),
};

vi.mock("@/components/visualization/MocapSkeleton3D", () => ({
  default: function Scene() {
    const ready = useReplayOrbit();
    useEffect(() => {
      ready?.(orbit);
      return () => ready?.(null);
    }, [ready]);
    return <div>Orbit</div>;
  },
}));

it("retains the recorded pose and range while changing the camera", async () => {
  vi.spyOn(window, "matchMedia").mockImplementation(() => ({
    matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  }) as never);
  const clip = {
    schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "z",
    joints: [{ name: "Hand", parent: null }],
    frames: [[[1, 1, 1]], [[2, 3, 4]], [[3, 3, 5]]],
  };
  const view = render(<KinematicsViewer document={clip} />);
  const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
  await screen.findByRole("group", { name: "Camera Views" });
  click("Save A");
  click("Next Frame");
  click("Set Start");
  click("Frame Marker");
  click("Center Here");
  expect(orbit.target.y).toBeCloseTo(0.7125);
  click("Fit Marker Path");
  expect(orbit.target.y).toBeCloseTo(0.83125);
  expect(screen.getByRole("status")).toHaveTextContent("Hand · Frames 2–3");
  const scene = () => screen.getByRole("img", { name: /3D Skeleton/ });
  expect(scene().className).toContain("-translate-y-1/6");
  click("Save B");
  fireEvent.change(screen.getByRole("slider", { name: "Frame" }), { target: { value: "2" } });
  expect(orbit.target.y).toBeCloseTo(0.83125);
  fireEvent.change(screen.getByRole("slider", { name: "Frame" }), { target: { value: "1" } });
  orbit.object.position.set(8, 2, 3);
  click("Recall A");
  expect(orbit.object.position.x).toBe(2);
  expect(scene().className).not.toContain("-translate-y-1/6");
  click("Recall B");
  expect(scene().className).toContain("-translate-y-1/6");
  expect(orbit.target.y).toBeCloseTo(0.83125);
  expect(screen.getByRole("slider", { name: "Frame" })).toHaveAttribute("min", "1");
  expect(screen.getByRole("row", { name: "Hand 2.000 3.000 4.000" })).toBeVisible();
  view.rerender(<KinematicsViewer document={{ ...clip }} />);
  expect(screen.getByRole("button", { name: "Recall A" })).toBeDisabled();
  expect(orbit.reset).toHaveBeenCalledOnce();
  expect(scene().className).not.toContain("-translate-y-1/6");
  expect(screen.queryByLabelText("Camera Marker")).toBeNull();
});
