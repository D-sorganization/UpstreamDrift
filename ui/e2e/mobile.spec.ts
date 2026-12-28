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

  test("a small screen keeps the ruler and current time visible on scroll", async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 640 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
    await page.goto("/tools/motion-capture");
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    await button("Capture Controls").click();
    await page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
      name: "clock.json", mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({
        schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "y",
        joints: [{ name: "Club", parent: null }],
        frames: Array.from({ length: 80 }, (_, i) => [[i / 100, 0, 0]]),
      })),
    });
    await page.getByRole("tab", { name: "Data" }).click();
    await button("Pin Time Ruler").click();
    const input = page.getByLabel("Offset (ms)");
    await input.fill("205");
    await input.press("Enter");
    await expect(page.getByText("Now +200 ms")).toBeVisible();
    await page.setViewportSize({ width: 360, height: 220 });
    const ruler = page.getByRole("region", { name: "Pinned Playback" });
    // Wait for the real scrollport to resize before computing the available travel.
    await expect.poll(() => ruler.evaluate((node) => node.closest("main")!.clientHeight)).toBe(220);
    const metrics = await ruler.evaluate((node) => {
      const box = node.closest("main")!;
      box.scrollTop = 0;
      const before = node.getBoundingClientRect().top - box.getBoundingClientRect().top;
      box.scrollTop = before + 60;
      const rect = node.getBoundingClientRect();
      const inset = parseFloat(getComputedStyle(box).paddingTop);
      const edge = box.getBoundingClientRect().top + box.clientTop + inset;
      return { delta: box.scrollTop - before, top: rect.top - edge,
        height: rect.height, overflow: node.scrollWidth - node.clientWidth };
    });
    expect(metrics.delta).toBeGreaterThan(20);
    expect(Math.abs(metrics.top)).toBeLessThan(1);
    expect(metrics.height).toBeLessThan(150);
    expect(metrics.overflow).toBeLessThanOrEqual(0);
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
