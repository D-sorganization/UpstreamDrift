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
