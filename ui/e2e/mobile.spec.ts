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
