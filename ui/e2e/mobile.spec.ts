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

test("review unequal swing durations without filling a missed checkpoint", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 850 });
  await installLauncherApiMocks(page);
  await page.goto("/tools/analysis");
  await page.getByText("Biomechanics and Convention Plots", { exact: true }).click();
  await page.getByText("Compare Two Swings", { exact: true }).click();
  const open = (label: string, times: number[]) => page.getByLabel(label, { exact: true }).setInputFiles({
    name: "phase.json", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({
      times, events: { top: 0, impact: 4, ["checkpoint".repeat(12)]: 1 },
      provenance: { source: label, world_frame: "world", convention: "SI", calibration_id: "test" },
      channels: { speed: { label: "Grip speed", unit: "m/s", frame: "lab",
        definition: "Grip centre speed", values: [0, 3, 7, 8, 10] } },
    })),
  });
  await open("Reference Clip", [0, 0.05, 0.1, 0.15, 0.2]);
  await open("Player Clip", [7, 7.075, 7.147, 7.225, 7.3]);
  await page.getByRole("button", { name: "Phase Checkpoints" }).click();
  const panel = page.getByRole("region", { name: "Compare Phase" });
  await expect(panel.getByText("Duration B − A · +100 ms")).toBeVisible();
  await expect(panel.getByText("147 ms · 49% · #2")).toBeVisible();
  await expect(panel.getByText("100 ms · 50% · #2")).toBeVisible();
  await panel.getByLabel("Tolerance").selectOption("0");
  await expect(panel.getByText("No sample in tolerance")).toHaveCount(1);
  await panel.getByLabel("Phase Intervals").selectOption("20");
  const slider = panel.getByLabel("Checkpoint", { exact: true });
  const plot = panel.getByRole("img", { name: /Measurements by phase/ });
  const centre = (el: typeof slider) => el.evaluate((node) => {
    const { left, width } = node.getBoundingClientRect();
    return left + width / 2;
  });
  expect(Math.abs(await centre(plot) - await centre(slider))).toBeLessThan(1);
  await slider.press("End");
  await expect(slider).toHaveAttribute("aria-valuetext", "100% of phase");
  await expect(panel.getByText("300 ms · 100% · #4")).toBeVisible();
  expect(await panel.evaluate((el) => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
});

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
