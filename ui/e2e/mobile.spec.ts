import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { test, expect } from "@playwright/test";
import {
  assertClipViolationsAllowlisted,
  assertSmallTargetsAllowlisted,
  auditHorizontalClip,
  auditSmallPrimaryTargets,
  type MobileAllowlistFile,
} from "./support/mobileLayoutAudit";
import { installLauncherApiMocks } from "./support/mockLauncherApi";

test("inspect a threshold on two recording clocks at 320 px", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 840 });
  await installLauncherApiMocks(page);
  await page.goto("/tools/analysis");
  await page.getByText("Biomechanics and Convention Plots", { exact: true }).click();
  await page.getByText("Compare Two Swings", { exact: true }).click();
  async function choose(label: string, interval: number) {
    const trace = {
      times: [0, 1, 2, 3, 4, 5].map((i) => 7 + i * interval),
      channels: { speed: { unit: "m/s", definition: "Speed", frame: "lab", values: [2, 5, 10, 9, 6, 4] } },
      events: { peak: 2 },
      provenance: { source: label, calibration_id: "demo", world_frame: "lab", convention: "SI" },
    };
    await page.getByLabel(label).setInputFiles({
      name: "speed.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(trace)),
    });
  }
  await choose("Reference Clip", 0.005);
  await choose("Player Clip", 0.010);
  const panel = page.getByRole("region", { name: "Event Bands" });
  await panel.getByRole("button", { name: "Event Bands" }).click();
  await expect(panel.getByText("2 samples · 10 ms")).toBeVisible();
  await panel.getByRole("button", { name: "Inspect 50%" }).click();
  await expect(panel.getByText("4 samples · 15 ms")).toBeVisible();
  await expect(panel.getByText("4 samples · 30 ms")).toBeVisible();
  await panel.getByLabel("Maximum Interval").selectOption("5");
  await expect(panel.getByText("One sample · span unresolved")).toBeVisible();
  expect(await panel.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
});

const allowlist = JSON.parse(
  readFileSync(
    join(dirname(fileURLToPath(import.meta.url)), "mobile_clip_allowlist.json"),
    "utf-8",
  ),
) as MobileAllowlistFile;

const MOBILE_ROUTES = [
  "/",
  "/simulation",
  "/tools/model-explorer",
  "/tools/lift-baseline",
  "/tools/analysis",
  "/tools/golf-simulator",
] as const;

const VIEWPORTS = [
  { name: "phone", width: 390, height: 844 },
  { name: "tablet", width: 768, height: 1024 },
] as const;

test.describe("mobile layout smoke (#14283)", () => {
  test.beforeEach(async ({ page }) => {
    await installLauncherApiMocks(page);
  });

  test("review a golden TRC file and its local JSON export on a phone", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    const posts: string[] = [];
    await page.route("**/api/tools/motion-capture/**", (route) => {
      if (route.request().method() === "POST") posts.push(route.request().url());
      return route.fulfill({ json: [] });
    });
    await page.goto("/tools/motion-capture");
    const button = (name: string) => page.getByRole("button", { name });
    await button("Capture Controls").click();
    await button("Review TRC Markers").click();
    const source = join(dirname(fileURLToPath(import.meta.url)), "../../tests/data/motion_pipeline/golden/sample.trc");
    await page.getByLabel("Local TRC File").filter({ visible: true }).setInputFiles(source);
    await expect(page.getByText("30 frames · 60 Hz · 6 markers · m")).toBeVisible();
    await expect(button("Open 3D Review")).toBeDisabled();
    await page.getByLabel("Up Axis").selectOption("y");
    await page.getByLabel("Complete Span").selectOption("0");
    const pending = page.waitForEvent("download");
    await button("Save Review JSON").click();
    const download = await pending;
    const chunks: Buffer[] = [];
    for await (const chunk of await download.createReadStream()) chunks.push(chunk);
    const result = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    expect(result.frames).toHaveLength(30);
    expect(result.frames[0][0]).toEqual([0.1, 1, 0]);
    expect(result.frame_rate_hz).toBe(60);
    expect(result.up_axis).toBe("y");
    await button("Open 3D Review").click();
    await page.getByRole("tab", { name: "Data" }).click();
    await expect(page.getByRole("row", { name: "RASI 0.100 1.000 0.000" })).toBeVisible();
    await button("Next Frame").click();
    await expect(page.getByRole("slider", { name: "Frame" })).toHaveValue("1");
    expect(posts).toEqual([]);
  });

  for (const viewport of VIEWPORTS) {
    test.describe(`${viewport.name} ${viewport.width}x${viewport.height}`, () => {
      test.use({
        viewport: { width: viewport.width, height: viewport.height },
        isMobile: viewport.width < 500,
        hasTouch: true,
        deviceScaleFactor: 2,
      });

      for (const route of MOBILE_ROUTES) {
        test(`clip and touch targets ${route}`, async ({ page }) => {
          await page.goto(route, { waitUntil: "networkidle" });
          await expect(page.locator("#root")).toBeVisible();

          const clipViolations = await auditHorizontalClip(page, viewport.width);
          assertClipViolationsAllowlisted(route, clipViolations, allowlist);

          const smallTargets = await auditSmallPrimaryTargets(page, 44);
          assertSmallTargetsAllowlisted(route, smallTargets, allowlist);
        });
      }
    });
  }
});

test("save and reopen both optical examples without a capture service", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 840 });
  await installLauncherApiMocks(page);
  await page.goto("/tools/analysis");
  await page.getByText("Biomechanics and Convention Plots", { exact: true }).click();
  await page.getByText("Compare Two Swings", { exact: true }).click();
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await button("Try Driver and Iron").click();
  const examples = page.getByRole("complementary", { name: "Optical Examples" });
  await expect(examples.getByText(/Driver · Impact #475 · Tour Baseline Impact #476/)).toBeVisible();
  await expect(examples.getByText(/7-iron · Impact #478 · Tour Baseline Impact #480/)).toBeVisible();
  expect(await examples.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
  async function save(label: string, frames: number) {
    const pending = page.waitForEvent("download");
    await button("Save " + label + " Example").click();
    const file = await pending;
    const bytes: Buffer[] = [];
    for await (const chunk of await file.createReadStream()) bytes.push(chunk);
    const buffer = Buffer.concat(bytes);
    const data = JSON.parse(buffer.toString("utf8"));
    expect(data.times).toHaveLength(frames);
    expect(data.channels.r_elbow.unit).toBe("deg");
    expect(data.provenance.convention).toContain("degrees");
    expect(data).not.toHaveProperty("markers");
    return { name: file.suggestedFilename(), mimeType: "application/json", buffer };
  }
  const a = await save("Driver", 654);
  const b = await save("Iron", 657);
  await button("Clear Clips").click();
  await page.getByLabel("Reference Clip").setInputFiles(a);
  await page.getByLabel("Player Clip").setInputFiles(b);
  await expect(page.getByText("Right arm angle (deg)", { exact: true })).toBeVisible();
  await expect(button("Try Driver and Iron")).toHaveCount(0);
  await page.getByLabel("Align At").selectOption("tour_baseline_impact");
  await expect(page.getByLabel("Review Time")).toHaveValue("0");
});

test("measure a local 3D angle and review its gaps at phone width", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await installLauncherApiMocks(page);
  await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
  await page.goto("/tools/motion-capture");
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await button("Capture Controls").click();
  await page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
    name: "angle.json", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({
      schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "y",
      joints: ["A".repeat(100), "Vertex", "C", "D"].map((name) => ({ name, parent: null })),
      frames: [[-1, 0, 0], [0, 0, 0], [1, 0, 1]].map((p) => [[1, 0, 0], [0, 0, 0], p, [0, 1, 0]]),
    })),
  });
  await button("Marker Angle").click();
  await button("Pin Angle").click();
  await button("Next Frame").click();
  await expect(page.getByText("Undefined", { exact: true })).toBeVisible();
  await button("Go to Minimum").click();
  await expect(page.getByText("−135.0° from frame 1")).toBeVisible();
  await page.getByLabel("Second Point").selectOption("3");
  await expect(page.getByText("90.0°", { exact: true })).toBeVisible();
  await expect(page.getByText(/from frame 1/)).toHaveCount(0);
  const panel = page.getByRole("region", { name: "Recorded Marker Angle" });
  expect(await panel.evaluate((el) => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
  await expect(button("Play")).toHaveCount(0);
});
