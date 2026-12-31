import { test, expect } from "@playwright/test";
import { installLauncherApiMocks } from "./support/mockLauncherApi";

test("take optical examples from timing to a lesson without losing selections", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 });
  await installLauncherApiMocks(page);
  await page.goto("/tools/analysis");
  await page.getByText("Biomechanics and Convention Plots", { exact: true }).click();
  await page.getByText("Compare Two Swings", { exact: true }).click();
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const click = (name: string) => button(name).click();
  await click("Try Driver and Iron");
  await click("Choose Review Tools");
  await click("Timing");
  await click("Phase Checkpoints");
  const phase = page.getByRole("region", { name: "Compare Phase" });
  await expect(phase.getByText("Duration B − A · +17.32 ms")).toBeVisible();
  await phase.getByLabel("Phase Intervals").selectOption("20");
  await phase.getByLabel("Tolerance").selectOption("0");
  await expect(phase.getByText("3 of 21 paired")).toBeVisible();
  await click("Check event timing");
  await click("Next A sample");
  const cursor = page.getByLabel("Review Time");
  expect(Number(await cursor.inputValue())).toBeCloseTo(1000 / 360);
  await click("Lesson");
  await expect(phase).toBeHidden();
  await click("Event Sheet");
  await page.getByLabel("Include top").check();
  await page.getByLabel("Include tour_baseline_impact").check();
  await page.getByLabel("Align At", { exact: true }).selectOption("tour_baseline_impact");
  await expect(cursor).toHaveValue("0");
  await click("Timing");
  await expect(phase.getByText("3 of 21 paired")).toBeVisible();
  await click("Lesson");
  await expect(page.getByLabel("Include top")).toBeChecked();
  const pending = page.waitForEvent("download");
  await click("Save Event JSON");
  const download = await pending;
  const chunks: Buffer[] = [];
  for await (const chunk of await download.createReadStream()) chunks.push(chunk);
  const saved = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  expect(saved.anchor).toBe("tour_baseline_impact");
  expect(saved.rows).toHaveLength(3);
  expect(saved.rows[1].a.ms).toBeCloseTo(-1000 / 360);
  expect(saved.rows[1].b.ms).toBeCloseTo(-2000 / 359);
  expect(saved.rows[2].b.index).toBe(480);
  await click("Reference Group");
  const group = page.getByRole("region", { name: "Group Comparison" });
  const trial = {
    times: [0, 0.1], events: { impact: 1 }, provenance: { source: "Practice", world_frame: "lab",
      convention: "SI", calibration_id: "test" },
    channels: { angle: { values: [0, 1], unit: "rad", definition: "Exercise", frame: "lab" } },
  };
  await group.getByLabel("Add One Golfer").setInputFiles({
    name: "local.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(trial)),
  });
  await expect(group.getByText(/Golfer 1 · 0\/1/)).toBeVisible();
  await click("Measurement");
  await expect(group).toBeHidden();
  await click("Lesson");
  await expect(group.getByText(/Golfer 1 · 0\/1/)).toBeVisible();
  const layout = page.getByRole("group", { name: "Comparison Layout" });
  expect(await layout.evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
  await click("Measurement");
  await click("Clear Clips");
  await click("Try Driver and Iron");
  await click("Choose Review Tools");
  await expect(button("Measurement")).toHaveAttribute("aria-pressed", "true");
  await click("Lesson");
  await click("Reference Group");
  await expect(group.getByText(/0 golfers · 0 of 0 swings/)).toBeVisible();
});
