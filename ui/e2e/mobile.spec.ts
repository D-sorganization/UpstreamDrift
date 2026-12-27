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

test.describe("recorded event sheet on a phone", () => {
  test.beforeEach(async ({ page }) => {
    await installLauncherApiMocks(page);
  });

  test("event labels stay separated on a phone and the saved sheet reopens", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/tools/analysis");
    await page.getByText("Biomechanics and Convention Plots", { exact: true }).click();
    await page.getByText("Compare Two Swings", { exact: true }).click();
    const load = (name: string, values: (number | null)[]) =>
      page.getByLabel(name, { exact: true }).setInputFiles({
        name: "private-file.json", mimeType: "application/json",
        buffer: Buffer.from(JSON.stringify({
          times: [0, 0.15, 0.4],
          provenance: { source: "Private", calibration_id: "Private", world_frame: "lab", convention: "SI" },
          events: { impact: 2, top: 0, WIDE_EVENT_NAME_THAT_WILL_BE_SHORTENED: 1 },
          channels: { speed: { unit: "m/s", frame: "club", label: "Club speed",
            definition: "Club centre speed", values } },
        })),
      });
    await load("Reference Clip", [0, 22, 44]);
    await load("Player Clip", [null, 18.3, 39.5]);
    await page.getByRole("button", { name: "Event Sheet" }).click();
    await page.getByLabel("Include top").check();
    await page.getByLabel(/^Include WIDE/).check();
    const image = page.getByRole("img", { name: "Club speed event comparison" });
    await expect(image).toBeVisible();
    const conflicts = await image.evaluate((svg) => {
      const labels = Array.from(svg.querySelectorAll("text")).map((node) => node.getBoundingClientRect());
      const bounds = svg.getBoundingClientRect();
      return labels.filter((r, i) => r.left < bounds.left || r.right > bounds.right ||
        r.top < bounds.top || r.bottom > bounds.bottom ||
        labels.slice(i + 1).some((s) => s.left < r.right && r.left < s.right &&
          s.top < r.bottom && r.top < s.bottom)).length;
    });
    expect(conflicts).toBe(0);
    const pending = page.waitForEvent("download");
    await page.getByRole("button", { name: "Save Event SVG" }).click();
    const download = await pending;
    const chunks: Buffer[] = [];
    for await (const chunk of await download.createReadStream()) chunks.push(chunk);
    const xml = Buffer.concat(chunks).toString("utf8");
    expect(xml).not.toContain("Private");
    expect(xml).toContain("Gap");
    expect(await page.evaluate(async (svg) => {
      const preview = new Image();
      preview.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
      await preview.decode();
      return preview.naturalWidth;
    }, xml)).toBe(1040);
  });
});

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
