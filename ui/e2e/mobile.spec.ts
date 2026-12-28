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
