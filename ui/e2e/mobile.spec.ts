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
