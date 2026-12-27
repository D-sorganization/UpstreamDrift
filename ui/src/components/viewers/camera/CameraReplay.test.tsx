import { fireEvent, render, screen } from "@testing-library/react";
import { useEffect } from "react";
import { Vector3 } from "three";
import { expect, it, vi } from "vitest";
import { KinematicsViewer } from "../KinematicsViewer";
import type { ReplayOrbit } from "./viewpoint";

const orbit = {
  object: { position: new Vector3(2, 1, 2) },
  target: new Vector3(),
  enableDamping: true,
  update: vi.fn(),
  reset: vi.fn(),
};

vi.mock("@/components/visualization/MocapSkeleton3D", () => ({
  default: function Scene({ onOrbitReady }: { onOrbitReady: (o: ReplayOrbit | null) => void }) {
    useEffect(() => {
      onOrbitReady(orbit);
      return () => onOrbitReady(null);
    }, [onOrbitReady]);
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
  orbit.object.position.set(8, 2, 3);
  click("Recall A");
  expect(orbit.object.position.x).toBe(2);
  expect(screen.getByRole("slider", { name: "Frame" })).toHaveAttribute("min", "1");
  expect(screen.getByRole("row", { name: "Hand 2.000 3.000 4.000" })).toBeVisible();
  view.rerender(<KinematicsViewer document={{ ...clip }} />);
  expect(screen.getByRole("button", { name: "Recall A" })).toBeDisabled();
  expect(orbit.reset).toHaveBeenCalledOnce();
});
