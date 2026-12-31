import { fireEvent, render, screen } from "@testing-library/react";
import * as THREE from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { Putt3DSimulationResponse } from "@/api/generated/types";
import { scenePose } from "@/utils/cameraPresets";

const loader = vi.hoisted(() => ({ failing: "" }));
vi.mock("three/examples/jsm/loaders/STLLoader.js", () => ({
  STLLoader: class {
    async loadAsync(url: string) {
      if (loader.failing && url.includes(loader.failing)) {
        throw new Error("truncated STL");
      }
      return new THREE.BufferGeometry().setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(9), 3),
      );
    }
  },
}));
vi.mock("@/avatar/Surface", () => ({
  Surface: ({ kind }: { kind: string }) => (
    <span data-testid="surface" data-kind={kind} />
  ),
}));
const kinds = () =>
  screen.queryAllByTestId("surface").map((node) => node.dataset.kind);

const camera = { position: { set: vi.fn() } };
const controls = { target: { set: vi.fn() }, update: vi.fn() };
vi.mock("@react-three/fiber", () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="putting-canvas">{children}</div>
  ),
  useThree: (pick: (state: object) => unknown) => pick({ camera, controls }),
}));

vi.mock("@react-three/drei", () => ({
  Line: () => <div data-testid="putt-trail" />,
  OrbitControls: () => <div data-testid="putting-orbit-controls" />,
}));

const result: Putt3DSimulationResponse = {
  roll_model: "usga-stimp-roll/1",
  samples: [
    {
      t_s: 0,
      x_m: 0,
      y_m: 0,
      z_m: 0,
      speed_mps: 2,
      spin_rad_s: -10,
      mode: "slide",
    },
    {
      t_s: 1,
      x_m: 1,
      y_m: 0,
      z_m: 0,
      speed_mps: 0,
      spin_rad_s: 0,
      mode: "rest",
    },
  ],
  collision: {
    ball_speed_mps: 2,
    putter_speed_before_mps: 1.8,
    putter_speed_after_mps: 1.55,
    launch_angle_deg: 2,
    spin_rad_s: -10,
    impulse_n_s: 0.09,
    contact_time_proxy_s: 0.0005,
    kinetic_energy_loss_j: 0.03,
    face_twist_rad_s: 0,
    twist_moment_n_m_s: 0,
  },
  surface: {
    width_m: 20,
    height_m: 20,
    grade_percent: 0,
    downhill_aspect_deg: 0,
    hole_x_m: 3,
    hole_y_m: 0,
  },
  holed: false,
  total_distance_m: 1,
  duration_s: 1,
  skid_distance_m: 0.2,
};

describe("PuttingScene3D", () => {
  it("renders an accessible orbitable green and trajectory", async () => {
    const { PuttingScene3D } = await import("./PuttingScene3D");
    render(
      <PuttingScene3D
        result={result}
        playbackTimeS={0.5}
        hoselToeM={0}
        hoselForwardM={0}
      />,
    );

    expect(screen.getByRole("img")).toHaveAttribute("tabIndex", "0");
    expect(screen.getByTestId("putting-canvas")).toBeInTheDocument();
    expect(screen.getByTestId("putt-trail")).toBeInTheDocument();
    expect(screen.getByTestId("putting-orbit-controls")).toBeInTheDocument();
  });

  it("places the camera at the chosen desktop view (#14474)", async () => {
    const { PuttingScene3D } = await import("./PuttingScene3D");
    render(
      <PuttingScene3D
        result={result}
        playbackTimeS={0}
        hoselToeM={0}
        hoselForwardM={0}
        view="overhead"
      />,
    );
    // Overhead looks down on the 3 m putt's tile middle from 9.42 m.
    const { eye, target } = scenePose(3, 0, 0, "overhead");
    const [[x, y, z], [tx, ty, tz]] = [eye, target];
    expect(camera.position.set).toHaveBeenLastCalledWith(x, z, y);
    expect(z).toBeCloseTo(9.42 * Math.sin((89 * Math.PI) / 180), 9);
    expect(controls.target.set).toHaveBeenLastCalledWith(tx, tz, ty);
    expect(controls.update).toHaveBeenCalled();
  });

  describe("shading and blade preview (#15829)", () => {
    beforeEach(() => {
      loader.failing = "";
    });

    async function openPreview() {
      const { PuttingScene3D } = await import("./PuttingScene3D");
      const view = render(
        <PuttingScene3D
          result={result}
          playbackTimeS={0}
          hoselToeM={0}
          hoselForwardM={0}
        />,
      );
      expect(kinds()).toEqual(["green"]);
      fireEvent.click(screen.getByRole("button", { name: "Blade preview" }));
      return view;
    }

    it("swaps the proxy for all seven shaded blade parts", async () => {
      const { container } = await openPreview();
      await vi.waitFor(() => expect(kinds()).toHaveLength(8));
      expect(kinds().sort()).toEqual(
        ["brushed", "chrome", "enamel", "green", "milled", "polymer", "polymer", "tungsten"],
      );
      expect(container.querySelector("boxgeometry[args='0.08,0.065,0.22']")).toBeNull();
      expect(screen.queryByRole("status")).toBeNull();
    });

    it("keeps the proxy and says so when one part fails", async () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      loader.failing = "cnc_milled_putter_face";
      const { container } = await openPreview();
      expect(await screen.findByRole("status")).toHaveTextContent(
        "Blade preview unavailable, showing proxy",
      );
      // Children of role="img" are presentational, so the status sits outside it.
      expect(screen.getByRole("img")).not.toContainElement(screen.getByRole("status"));
      expect(kinds()).toEqual(["green"]);
      expect(container.querySelector("boxgeometry[args='0.08,0.065,0.22']")).not.toBeNull();
      expect(warn).toHaveBeenCalledWith(
        "Blade preview unavailable; failed parts:",
        [expect.objectContaining({ part: "cnc_milled_putter_face" })],
      );
      fireEvent.click(screen.getByRole("button", { name: "Blade preview" }));
      expect(screen.queryByRole("status")).toBeNull();
      warn.mockRestore();
    });

    it("clears the warning when a replay loads the blade", async () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      loader.failing = "cnc_milled_putter_face";
      const { rerender } = await openPreview();
      await screen.findByRole("status");

      loader.failing = "";
      const { PuttingScene3D } = await import("./PuttingScene3D");
      // The putter leaves the scene after the stroke and reloads on rewind.
      for (const time of [5, 0]) {
        rerender(
          <PuttingScene3D
            result={result}
            playbackTimeS={time}
            hoselToeM={0}
            hoselForwardM={0}
          />,
        );
      }
      await vi.waitFor(() => expect(kinds()).toHaveLength(8));
      expect(screen.queryByRole("status")).toBeNull();
      warn.mockRestore();
    });
  });
});
