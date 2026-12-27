import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { test, expect, type Page } from "@playwright/test";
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
          if (route === "/") {
            await expect(page.getByRole("link", { name: "Import swing video" })).toBeVisible();
          }

          const clipViolations = await auditHorizontalClip(page, viewport.width);
          assertClipViolationsAllowlisted(route, clipViolations, allowlist);

          const smallTargets = await auditSmallPrimaryTargets(page, 44);
          assertSmallTargetsAllowlisted(route, smallTargets, allowlist);
        });
      }
    });
  }
});

function trackThreeRequests(page: Page): string[] {
  const three: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (/\/assets\/three-[\w-]+\.js$/.test(path)) three.push(path);
  });
  return three;
}

test("keeps 3D off the initial Analysis Tools route", async ({ page }) => {
  await installLauncherApiMocks(page);
  const three = trackThreeRequests(page);
  await page.goto("/tools/analysis", { waitUntil: "networkidle" });
  await expect(page.getByRole("heading", { name: "Analysis Tools", exact: true })).toBeVisible();
  expect(three).toEqual([]);
});

test("downloads the 3D runtime only when the coach opens a local scene", async ({ page }) => {
  await installLauncherApiMocks(page);
  const three = trackThreeRequests(page);
  await page.goto("/", { waitUntil: "networkidle" });
  const open = page.getByRole("link", { name: "Import C3D / OpenCap" });
  await expect(open).toBeVisible();
  expect(three).toEqual([]);
  await open.click();
  const input = page.getByLabel("Review Local 3D Clip").first();
  await expect(input).toBeAttached();
  await page.waitForLoadState("networkidle");
  expect(three).toEqual([]);
  await input.setInputFiles({
    name: "wrist.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify({
        schema_version: "kinematics-3d/1",
        frame_rate_hz: 100,
        up_axis: "y",
        joints: [{ name: "Wrist", parent: null }],
        frames: [[[0, 0, 0]], [[0.2, 0.1, 0]]],
      }),
    ),
  });
  await expect(page.getByRole("slider", { name: "Frame", exact: true })).toBeVisible();
  await expect.poll(() => three.length).toBe(1);
});
