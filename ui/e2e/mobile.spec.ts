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
  // Reopen the exact download as a standalone SVG. Managed browsers can
  // disallow top-level data URLs. Keep this response local and inert.
  const path = "/__test__/swing-positions.svg";
  await page.route(path, (route) => route.fulfill({
    contentType: "image/svg+xml; charset=utf-8",
    headers: { "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'" },
    body: xml,
  }), { times: 1 });
  await page.goto(path);
  await expect(page.locator("svg > g[transform]")).toHaveCount(10);
  await expect(page.locator("g[transform] text")).not.toHaveCount(0);
  await expect(page.locator("circle")).toHaveCount(4);
  await expect(page.locator("script, a, image, foreignObject, parsererror")).toHaveCount(0);
  const overflow = await page.locator("g[transform] text").evaluateAll((nodes) =>
    nodes.flatMap((node) => {
      const box = (node as SVGTextElement).getBBox();
      const fits = box.x >= 0 && box.y >= 0 && box.x + box.width <= 228 && box.y + box.height <= 256;
      return fits ? [] : [{ text: node.textContent, x: box.x, y: box.y, width: box.width, height: box.height }];
    })
  );
  expect(overflow).toEqual([]);
});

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
