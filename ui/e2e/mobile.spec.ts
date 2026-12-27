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
});
