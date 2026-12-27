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

test("a phone can export and reopen a recorded swing sheet", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 820 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await installLauncherApiMocks(page);
  await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
  await page.goto("/tools/motion-capture");
  await page.getByRole("button", { name: "Capture Controls" }).click();
  await page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
    name: "do-not-publish.json", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({
      schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "y",
      joints: [{ name: "Private 1", parent: null }, { name: "Private 2", parent: "Private 1" }],
      frames: [[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 1, 0]]],
    })),
  });
  const button = (name: string | RegExp) => page.getByRole("button", { name });
  await button("Position Sheet").click();
  await button(/^P4 /).click();
  await button("Mark Position").click();
  await button("Next Frame").click();
  await button(/^P7 /).click();
  await button("Mark Position").click();
  await button(/^P4 /).click();
  await button("Go to Pose").click();
  await expect(page.getByRole("slider", { name: "Frame" })).toHaveValue("0");
  const sheet = page.getByRole("group", { name: "Swing Positions" });
  expect(await sheet.evaluate((node) => node.getBoundingClientRect().right <= innerWidth + 1)).toBe(true);

  const pending = page.waitForEvent("download");
  await button("Save Sequence SVG").click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe("swing-positions.svg");
  const chunks: Buffer[] = [];
  for await (const chunk of await download.createReadStream()) chunks.push(chunk);
  const xml = Buffer.concat(chunks).toString("utf8");
  expect(xml).not.toMatch(/Private|do-not-publish/);
  expect(xml).toContain("−10 ms");
  // Open the exact download as a document without relying on data URL navigation.
  await page.route("**/swing-positions.svg", (route) =>
    route.fulfill({ contentType: "image/svg+xml", body: xml }), { times: 1 });
  await page.goto("/swing-positions.svg");
  await expect(page.locator("circle")).toHaveCount(4);
  await expect(page.locator("script, a, image, foreignObject, parsererror")).toHaveCount(0);
  const overflow = await page.locator("g[transform] text").evaluateAll((nodes) =>
    nodes.flatMap((node) => {
      const box = (node as SVGTextElement).getBBox();
      const fits = box.x >= 0 && box.x + box.width <= 228 && box.y + box.height <= 256;
      return fits ? [] : [{ text: node.textContent, x: box.x, y: box.y, width: box.width, height: box.height }];
    })
  );
  expect(overflow).toEqual([]);
});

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
    await button("Position Sheet").click();
    await button("Mark Position").click();
    await button("Next Frame").click();
    await button("Set Start").click();
    await button("Go to Pose").click();
    await expect(page.getByRole("slider", { name: "Frame" })).toHaveValue("1");
    await button("Position Sheet").click();
    await page.getByRole("tab", { name: "Scene" }).click();
    await page.getByRole("combobox", { name: "Camera" }).selectOption("XY");
    await button("Pin Pose").click();
    await button("Next Frame").click();
    await button("Go to Pin").click();
    await expect(page.getByRole("slider", { name: "Frame" })).toHaveValue("1");
    await button("Compare Local Swing").click();
    await page.getByLabel("Reference Clip").setInputFiles({
      name: "comparison.json", mimeType: "application/json", buffer: Buffer.concat(chunks),
    });
    await expect(page.getByText("Frame 2 · Offset 0 ms")).toBeVisible();
    await button("Inspect path plane").click();
    await expect(button("Close path plane")).toBeVisible();
    await button("Marker Speed").click();
    await page.getByLabel("Speed Units").selectOption("metric");
    await expect(page.getByText("No preceding interval")).toBeVisible();
    await button("Marker Angle").click();
    await button("Pin Angle").click();
    const angle = page.getByRole("region", { name: "Recorded Marker Angle" });
    await expect(angle.getByText("180.0°", { exact: true })).toBeVisible();
    await button("Go to Fastest Interval").click();
    const speed = page.getByRole("region", { name: "Recorded Marker Speed" });
    await expect(speed.getByText(/^Frames .*m\/s$/)).toBeVisible();
    const frame = page.getByRole("slider", { name: "Frame", exact: true });
    const peak = await frame.inputValue();
    expect(Number(peak)).toBeGreaterThan(1);
    await button("Marker Links").click();
    await page.getByLabel("Connect To").selectOption(result.joints[1].name);
    await expect(frame).toHaveValue(peak);
    await expect(angle.getByText("0.0° from frame 2")).toBeVisible();
    await page.getByRole("tab", { name: "Paired Views" }).click();
    await expect(page.getByRole("img", { name: "Face-On · RASI" }).locator("line")).toHaveCount(1);
    await button("Position Sheet").click();
    await expect(page.getByRole("button", { name: /^P1 .*Frame 2$/ }).locator("line")).toHaveCount(1);
    await button("Go to Pose").click();
    await expect(frame).toHaveValue("1");
    await expect(page.getByText("No preceding interval")).toBeVisible();
    expect(posts).toEqual([]);
  });

  test("a coach can reuse a marker layout on a reordered phone recording", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 820 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
    await page.goto("/tools/motion-capture");
    const button = (name: string) => page.getByRole("button", { name });
    await button("Capture Controls").click();
    const open = (names: string[]) =>
      page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
        name: "local.json", mimeType: "application/json",
        buffer: Buffer.from(JSON.stringify({
          schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "y",
          joints: names.map((name) => ({ name, parent: null })),
          frames: [[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 1, 0]]],
        })),
      });
    await open(["Grip", "Tip"]);
    await button("Marker Links").click();
    await page.getByLabel("Connect To").selectOption("Tip");
    const pending = page.waitForEvent("download");
    await button("Save Link Template").click();
    const download = await pending;
    const chunks: Buffer[] = [];
    for await (const chunk of await download.createReadStream()) chunks.push(chunk);
    const buffer = Buffer.concat(chunks);
    expect(JSON.parse(buffer.toString("utf8"))).toEqual({
      schema_version: "marker-links/1",
      joints: [{ name: "Grip", parent: "Tip" }, { name: "Tip", parent: null }],
    });
    await button("Return to Capture").click();
    await button("Capture Controls").click();
    await open(["Tip", "Grip"]);
    await expect(button("Marker Links")).toHaveAttribute("aria-expanded", "false");
    await button("Marker Links").click();
    await page.getByLabel("Load Link Template").setInputFiles({
      name: download.suggestedFilename(), mimeType: "application/json", buffer,
    });
    await expect(page.getByText("1 link", { exact: true })).toBeVisible();
    await page.getByLabel("From Marker").selectOption("Grip");
    await expect(page.getByLabel("Connect To")).toHaveValue("Tip");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  });

  test("a phone can rewind inside the current review range", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: "no-preference" });
    await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
    await page.goto("/tools/motion-capture");
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    await button("Capture Controls").click();
    await page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
      name: "demo.json", mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({
        schema_version: "kinematics-3d/1", frame_rate_hz: 20, up_axis: "y",
        joints: [{ name: "Point", parent: null }],
        frames: Array.from({ length: 8 }, (_, i) => [[i / 10, 0, 0]]),
      })),
    });
    await page.getByRole("tab", { name: "Data" }).click();
    await button("Next Frame").click();
    await button("Set Start").click();
    const slider = page.getByRole("slider", { name: "Frame", exact: true });
    await slider.press("End");
    await expect(slider).toHaveValue("7");
    await page.getByLabel("Playback Direction").selectOption({ label: "Reverse" });
    await page.getByLabel("Smooth Motion").check();
    await button("Play").click();
    await expect(slider).toHaveValue("1");
    await expect(button("Play")).toBeVisible();
    await expect(page.getByRole("row", { name: "Point 0.100 0.000 0.000" })).toBeVisible();
    await page.getByLabel("Playback Direction").selectOption({ label: "Out and Back" });
    await slider.press("End");
    await button("Play").click();
    await expect(slider).toHaveValue("1");
    await expect(button("Play")).toBeVisible();
    await expect(slider).toHaveAttribute("min", "1");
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

  for (const viewport of VIEWPORTS) {
    test.describe(`${viewport.name} ${viewport.width}x${viewport.height}`, () => {
      test.use({
        viewport: { width: viewport.width, height: viewport.height },
        isMobile: viewport.width < 500,
        hasTouch: true,
        deviceScaleFactor: 2,
      });

      test("paired projections share scale and recorded movement", async ({ page }) => {
        await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
        await page.emulateMedia({ reducedMotion: "reduce" });
        await page.goto("/tools/motion-capture");
        await page.getByRole("button", { name: "Capture Controls" }).click();
        const primary = {
          schema_version: "kinematics-3d/1", frame_rate_hz: 100, up_axis: "z",
          joints: [{ name: "Hand", parent: null }],
          frames: [[[1, 1, 1]], [[2, 3, 4]], [[3, 3, 5]]],
        };
        await page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
          name: "hand.json", mimeType: "application/json",
          buffer: Buffer.from(JSON.stringify(primary)),
        });
        await page.getByRole(viewport.width < 768 ? "tab" : "button", { name: "Paired Views" }).click();
        const panel = page.getByRole("region", { name: "Paired Projections" });
        await panel.getByRole("button", { name: "Pin Frame" }).click();
        await page.getByRole("button", { name: "Next Frame" }).click();
        await expect(panel.locator("dd")).toHaveText(["+1.000 m", "−2.000 m", "+3.000 m"]);

        const diagrams = panel.getByRole("img");
        await expect(diagrams).toHaveCount(2);
        const metrics = await diagrams.evaluateAll((views) => views.map((svg) => {
          const solid = svg.querySelector('circle[r="7"]')!.getBoundingClientRect();
          const pin = svg.querySelector('circle[r="10"]')!.getBoundingClientRect();
          return {
            dx: solid.x + solid.width / 2 - pin.x - pin.width / 2,
            dy: solid.y + solid.height / 2 - pin.y - pin.height / 2,
            width: svg.getBoundingClientRect().width,
          };
        }));
        expect(metrics[0].dx).toBeGreaterThan(0);
        expect(metrics[1].dx).toBeCloseTo(-2 * metrics[0].dx, 0);
        expect(metrics[0].dy).toBeCloseTo(-3 * metrics[0].dx, 0);
        expect(metrics[1].dy).toBeCloseTo(metrics[0].dy, 0);
        expect(metrics[0].width).toBeCloseTo(metrics[1].width, 0);
        expect(await panel.evaluate((node) => node.scrollWidth <= node.clientWidth + 1)).toBe(true);
        await panel.getByRole("button", { name: "Clear Pin" }).click();
        await expect(panel.locator("dd")).toHaveCount(0);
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

  test("a saved camera and the recorded frame survive the paired views", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 820 });
    await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
    await page.goto("/tools/motion-capture");
    await page.getByLabel("Review Local 3D Clip").filter({ visible: true }).setInputFiles({
      name: "link.json", mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({
        schema_version: "kinematics-3d/1", frame_rate_hz: 2, up_axis: "z",
        joints: [{ name: "Grip", parent: null }, { name: "Tip", parent: "Grip" }],
        frames: [[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 1]]],
      })),
    });
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    await expect(page.getByTestId("mocap-skeleton-3d").locator("canvas")).toBeVisible();
    await button("Save A").click();
    await button("Reset Camera").click();
    await button("Paired Views").click();
    await expect(page.getByRole("region", { name: "Paired Projections" })).toBeVisible();
    await button("Paired Views").click();
    await button("Recall A").click();
    await expect(page.getByText("Restored camera A")).toBeVisible();
    await expect(page.getByRole("slider", { name: "Frame" })).toHaveValue("0");
  });
});

test.describe("local swing comparison", () => {
  for (const width of [320, 1280]) {
    test(`reference timing at ${width} px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 820 });
      await page.emulateMedia({ reducedMotion: "reduce" });
      await installLauncherApiMocks(page);
      await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
      await page.goto("/tools/motion-capture");
      if (width < 1024) await page.getByRole("button", { name: "Capture Controls" }).click();
      const select = (label: string, rate: number, up: string, points: number[][]) =>
        page.getByLabel(label, { exact: true }).filter({ visible: true }).setInputFiles({
          name: "synthetic.json",
          mimeType: "application/json",
          buffer: Buffer.from(JSON.stringify({
            schema_version: "kinematics-3d/1", up_axis: up, frame_rate_hz: rate,
            joints: [{ name: "Hand", parent: null }],
            frames: points.map((point) => [point]),
          })),
        });
      await select("Review Local 3D Clip", 100, "z", [[1, 1, 1], [2, 3, 4], [3, 3, 5], [4, 3, 6]]);
      await page.getByRole("button", { name: "Compare Local Swing" }).click();
      await select("Reference Clip", 50, "y", [[10, 6, 4], [12, 10, 2]]);
      const plot = page.getByRole("img", { name: /Height Change against/ });
      await expect(plot).toBeVisible();
      const next = page.getByRole("button", { name: "Next Frame" });
      await next.click();
      await expect(page.getByText("Frame 1 · Offset −10 ms")).toBeVisible();
      await next.click();
      await expect(page.getByText("4.000 m", { exact: true })).toHaveCount(2);
      await expect(page.getByText("Frame 2 · Offset 0 ms")).toBeVisible();
      const bounds = await plot.boundingBox();
      expect(bounds!.width).toBeGreaterThan(160);
      expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(width + 1);
      await next.click();
      await expect(page.getByText("Outside Reference Clip")).toBeVisible();
      await expect(plot.locator("circle")).toHaveCount(2);
      await page.getByRole("button", { name: "Remove Reference" }).click();
      await expect(plot).toHaveCount(0);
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
