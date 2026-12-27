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
