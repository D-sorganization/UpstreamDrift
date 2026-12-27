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

test("save and reopen both optical examples without a capture service", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 840 });
  await installLauncherApiMocks(page);
  await page.goto("/tools/analysis");
  await page.getByText("Biomechanics and Convention Plots", { exact: true }).click();
  await page.getByText("Compare Two Swings", { exact: true }).click();
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await button("Try Driver and Iron").click();
  const examples = page.getByRole("complementary", { name: "Optical Examples" });
  await expect(examples.getByText(/Driver · Impact #475 · Tour Baseline Impact #476/)).toBeVisible();
  await expect(examples.getByText(/7-iron · Impact #478 · Tour Baseline Impact #480/)).toBeVisible();
  expect(await examples.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
  async function save(label: string, frames: number) {
    const pending = page.waitForEvent("download");
    await button("Save " + label + " Example").click();
    const file = await pending;
    const bytes: Buffer[] = [];
    for await (const chunk of await file.createReadStream()) bytes.push(chunk);
    const buffer = Buffer.concat(bytes);
    const data = JSON.parse(buffer.toString("utf8"));
    expect(data.times).toHaveLength(frames);
    expect(data.channels.r_elbow.unit).toBe("deg");
    expect(data.provenance.convention).toContain("degrees");
    expect(data).not.toHaveProperty("markers");
    return { name: file.suggestedFilename(), mimeType: "application/json", buffer };
  }
  const a = await save("Driver", 654);
  const b = await save("Iron", 657);
  await button("Clear Clips").click();
  await page.getByLabel("Reference Clip").setInputFiles(a);
  await page.getByLabel("Player Clip").setInputFiles(b);
  await expect(page.getByText("Right arm angle (deg)", { exact: true })).toBeVisible();
  await expect(button("Try Driver and Iron")).toHaveCount(0);
  await page.getByLabel("Align At").selectOption("tour_baseline_impact");
  await expect(page.getByLabel("Review Time")).toHaveValue("0");
});
