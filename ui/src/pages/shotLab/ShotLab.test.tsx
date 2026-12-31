import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  applyBackendStatusPort,
  resetTauriSupervisedPortForTests,
} from "@/api/backend";
import { launcherFetch } from "@/api/launcherFetch";
import type { LabRequest } from "@/api/generated/types";
import { saveBlob } from "@/utils/saveBlob";
import { BallFlightPage } from "../BallFlight";

// Keep the real apiFetch and Tauri URL resolution. Replace only the transport.
vi.mock("@/api/launcherFetch", () => ({ launcherFetch: vi.fn() }));
vi.mock("@/utils/saveBlob", () => ({ saveBlob: vi.fn() }));
vi.mock("@/components/visualization/BallFlightScene3D", () => ({
  BallFlightScene3D: () => null,
}));

const endpoint = "/api/v1/tools/shot-lab";
const neutral = { aim_deg: 0, alignment_gain: 0, grip_gain: 0, loft_deg: 12 };
const fade = { ...neutral, alignment_gain: 0.5, grip_gain: 0.5 };
const controls = {
  presets: {
    custom: neutral,
    neutral,
    fade,
    draw: fade,
    low: { ...neutral, loft_deg: 9 },
    high: { ...neutral, loft_deg: 15 },
  },
  spreads: { aim_deg: 1 },
  fields: [
    { key: "aim_deg", label: "Aim (°)", minimum: -10, maximum: 10, step: 0.5, group: "Setup" },
    ...["alignment", "grip"].map((key) => ({
      key: key + "_gain", label: key + " gain", minimum: 0, maximum: 1, step: 0.1,
      group: "Transfer Fraction (Assumed)",
    })),
    { key: "loft_deg", label: "Loft (°)", minimum: 1, maximum: 80, step: 1, group: "Delivery and Arc" },
  ],
  max_count: 100,
  count: 30,
  seed: 42,
};
const disclaimer = "Simulated · Assumed variability · Golfer does not adapt · distance unvalidated (#15443)";
const committed: LabRequest = {
  preset: "fade",
  values: { ...fade, aim_deg: 2.5, grip_gain: 0.3 },
  spreads: {
    aim_deg: 0.75, open_deg: 1, strong_deg: 2, ball_mm: 10,
    residual_face_deg: 0.5, residual_path_deg: 0.5, strike_toe_mm: 4, strike_high_mm: 3,
  },
  left: true, setup: false, residual: true, count: 15, seed: 321,
};
const preview = {
  request: committed,
  notes: [disclaimer, "Small sample"],
  groups: [{ label: "Fade", summary: "Ground 2 · Miss 1", readout: "Launch 11°", flights: [null, { launch_deg: 11 }] }],
  plots: [{ title: "Landing", png: "YWJj" }],
};
const video = () => new Response("mp4", { headers: { "Content-Type": "video/mp4" } });
const exportButton = () => screen.getByRole("button", { name: "Export Video" });
const transport = vi.mocked(launcherFetch);
const change = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const run = () => screen.getByRole("button", { name: "Run Preview" });

function openLab() {
  render(<BallFlightPage />);
  fireEvent.click(screen.getByRole("button", { name: "Shot Lab" }));
}

beforeEach(() => {
  vi.mocked(saveBlob).mockClear();
  transport.mockReset().mockImplementation(async (input) => {
    const path = String(input);
    if (path.endsWith("/ball-flight/models")) return Response.json({ models: [] });
    if (path.endsWith(endpoint + "/controls")) return Response.json(controls);
    if (path.endsWith(endpoint + "/preview")) return Response.json(preview);
    if (path.endsWith(endpoint + "/video")) return video();
    throw new Error("Unexpected request " + path);
  });
});

afterEach(() => {
  resetTauriSupervisedPortForTests();
  vi.unstubAllGlobals();
});

describe("Shot Lab", () => {
  it("opens beside the tracer with server defaults and clear assumptions", async () => {
    openLab();
    expect(await screen.findByLabelText("Preset")).toHaveValue("custom");
    expect(screen.queryByRole("button", { name: "Export Video" })).toBeNull();
    for (const text of ["Simulated", "Golfer does not adapt", "Assumed variability", "distance unvalidated (#15443)"]) {
      expect(screen.getByText(text)).toBeInTheDocument();
    }
    expect(screen.getByLabelText("alignment gain")).toBeDisabled();
    expect(screen.getByLabelText("grip gain")).toBeDisabled();
    expect(screen.getByText(/Alignment has no effect/)).toBeInTheDocument();
    expect(screen.getByText(/Grip has no effect/)).toBeInTheDocument();
    expect(screen.getByLabelText("Seed")).toHaveValue(42);
    expect(screen.getByLabelText("Attempts per group")).toHaveValue(30);
    for (const preset of ["Fade", "Draw", "Low", "High"]) {
      expect(screen.getByRole("option", { name: preset + " (illustrative)" })).toBeInTheDocument();
    }
    change("Preset", "high");
    expect(screen.getByLabelText("Loft (°)")).toHaveValue(15);
    change("Preset", "neutral");
    expect(screen.getByLabelText("alignment gain")).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Shot Tracer" }));
    expect(screen.getByTestId("simulate-btn")).toBeInTheDocument();
  });

  it.each(["", "http://localhost:38427"])(
    "posts the same scenario and renders the returned comparison at %s",
    async (origin) => {
      if (origin) {
        vi.stubGlobal("__TAURI_INTERNALS__", {});
        applyBackendStatusPort({ port: 38427 });
      }
      openLab();
      await screen.findByLabelText("Preset");
      change("Preset", "fade");
      expect(screen.getByLabelText("grip gain")).toBeEnabled();
      change("grip gain", "0.3");
      change("Aim (°)", "2.5");
      change("Aim (°) SD", "0.75");
      change("Seed", "321");
      change("Attempts per group", "15");
      fireEvent.click(screen.getByLabelText("Left-handed"));
      fireEvent.click(screen.getByLabelText("Setup variability"));
      fireEvent.click(run());
      expect(await screen.findByText("Ground 2 · Miss 1")).toBeInTheDocument();
      expect(transport.mock.calls[1][0]).toBe(origin + endpoint + "/controls");
      const [url, options] = transport.mock.calls[2];
      expect(url).toBe(origin + endpoint + "/preview");
      expect(options?.method).toBe("POST");
      expect(JSON.parse(String(options?.body))).toEqual({
        preset: "fade", values: { ...fade, aim_deg: 2.5, grip_gain: 0.3 },
        spreads: { aim_deg: 0.75 }, seed: 321, count: 15,
        left: true, setup: false, residual: true,
      });
      expect(screen.getByText("Launch 11°")).toBeInTheDocument();
      expect(screen.getByText("Small sample")).toBeInTheDocument();
      expect(screen.getByText(disclaimer)).toHaveClass("lg:hidden");
      expect(screen.getByRole("img", { name: "Landing" })).toHaveAttribute(
        "src", "data:image/png;base64,YWJj",
      );
      fireEvent.click(exportButton());
      expect(await screen.findByText("Video download started.")).toBeInTheDocument();
      const [videoUrl, videoOptions] = transport.mock.calls[3];
      expect(videoUrl).toBe(origin + endpoint + "/video");
      expect(videoOptions?.method).toBe("POST");
      expect(videoOptions?.headers).toMatchObject({ "Content-Type": "application/json" });
      expect(JSON.parse(String(videoOptions?.body))).toEqual(committed);
      expect(saveBlob).toHaveBeenCalledWith(
        expect.objectContaining({ type: "video/mp4", size: 3 }), "shot-lab-fade.mp4",
      );
      fireEvent.click(screen.getByLabelText("Residual variability"));
      expect(screen.queryByText("Launch 11°")).toBeNull();
      expect(screen.queryByRole("img", { name: "Landing" })).toBeNull();
    },
  );

  it("blocks empty, fractional integer and out-of-range values before sending", async () => {
    openLab();
    await screen.findByLabelText("Preset");
    for (const [label, value, reset] of [
      ["Aim (°)", "", "0"], ["Aim (°)", "-11", "0"], ["Aim (°) SD", "101", "1"],
      ["Seed", "1.25", "1"], ["Seed", "2147483648", "0"],
      ["Attempts per group", "0", "1"], ["Attempts per group", "101", "100"],
    ]) {
      change(label, value);
      expect(run()).toBeDisabled();
      expect(screen.getByRole("alert")).toHaveTextContent(label);
      change(label, reset);
      expect(run()).toBeEnabled();
    }
    expect(transport).toHaveBeenCalledTimes(2);
  });

  it("discards late responses when an input changes and handles no valid flights", async () => {
    openLab();
    await screen.findByLabelText("Preset");
    let complete!: (response: Response) => void;
    transport.mockReturnValueOnce(new Promise((resolve) => { complete = resolve; }));
    fireEvent.click(run());
    change("Seed", "13");
    await act(async () => complete(Response.json(preview)));
    expect(screen.queryByText("Launch 11°")).toBeNull();
    transport.mockResolvedValueOnce(Response.json({ notes: ["All misses"], groups: [], plots: [] }));
    fireEvent.click(run());
    expect(await screen.findByText("All misses")).toBeInTheDocument();
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryByRole("button", { name: "Export Video" })).toBeNull();
  });

  it("shows a preview failure and permits a retry", async () => {
    openLab();
    await screen.findByLabelText("Preset");
    transport.mockResolvedValueOnce(Response.json({ detail: "Invalid flight" }, { status: 400 }));
    fireEvent.click(run());
    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid flight");
    fireEvent.click(run());
    expect(await screen.findByText("Launch 11°")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("Shot Lab video", () => {
  async function showPreview() {
    openLab();
    await screen.findByLabelText("Preset");
    change("Preset", "fade");
    fireEvent.click(run());
    await screen.findByText("Launch 11°");
  }

  it.each(["edit", "unmount"])("cancels a single in-flight export on %s", async (action) => {
    await showPreview();
    let complete!: (response: Response) => void;
    transport.mockReturnValueOnce(new Promise((resolve) => { complete = resolve; }));
    const button = exportButton();
    fireEvent.click(button);
    expect(button).toBeDisabled();
    expect(button).toHaveTextContent("Exporting");
    fireEvent.click(button);
    expect(transport).toHaveBeenCalledTimes(4);
    const signal = transport.mock.calls[3][1]?.signal;
    if (action === "edit") change("Seed", "19");
    else fireEvent.click(screen.getByRole("button", { name: "Shot Tracer" }));
    expect(signal?.aborted).toBe(true);
    await act(async () => complete(video()));
    expect(saveBlob).not.toHaveBeenCalled();
  });

  it("keeps the preview and permits retry after an export error or invalid response", async () => {
    await showPreview();
    transport.mockResolvedValueOnce(Response.json({ detail: "Encoder unavailable" }, { status: 503 }));
    fireEvent.click(exportButton());
    expect(await screen.findByRole("alert")).toHaveTextContent("Encoder unavailable");
    expect(screen.getByText("Launch 11°")).toBeInTheDocument();
    for (const invalid of [new Response("HTML"), new Response("", { headers: { "Content-Type": "video/mp4" } })]) {
      transport.mockResolvedValueOnce(invalid);
      fireEvent.click(exportButton());
      expect(await screen.findByRole("alert")).toHaveTextContent("MP4");
      expect(saveBlob).not.toHaveBeenCalled();
    }
    fireEvent.click(exportButton());
    expect(await screen.findByText("Video download started.")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(saveBlob).toHaveBeenCalledTimes(1);
  });

  it("does not offer an export when only the neutral baseline has flights", async () => {
    openLab();
    await screen.findByLabelText("Preset");
    transport.mockResolvedValueOnce(Response.json({
      ...preview,
      groups: [
        { ...preview.groups[0], label: "Neutral" },
        { ...preview.groups[0], summary: "No valid flight", flights: [null] },
      ],
    }));
    fireEvent.click(run());
    await screen.findByText("No valid flight");
    expect(screen.queryByRole("button", { name: "Export Video" })).toBeNull();
  });
});
