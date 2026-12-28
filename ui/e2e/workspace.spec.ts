import { expect, test } from "@playwright/test";

test.describe("Motion Capture workspace drawers", () => {
  test.use({ isMobile: false, hasTouch: true, deviceScaleFactor: 1 });

  test("keeps each side reachable at its own dock breakpoint", async ({ page }) => {
    await page.route("**/api/tools/motion-capture/**", (route) => route.fulfill({ json: [] }));
    await page.setViewportSize({ width: 1024, height: 900 });
    await page.goto("/tools/motion-capture");
    const controls = page.getByRole("button", { name: "Capture Controls" });
    const details = page.getByRole("button", { name: "Joint Data", exact: true });
    const dock = page.getByRole("heading", { name: "Joint Data" });
    const leftDock = page.getByRole("heading", { name: "Motion Capture" });

    for (const width of [1024, 1279, 1280, 1023, 390]) {
      await page.setViewportSize({ width, height: 900 });
      if (width < 1024) {
        await expect(controls).toBeVisible();
        await expect(leftDock).toBeHidden();
      } else {
        await expect(controls).toBeHidden();
        await expect(leftDock).toBeVisible();
      }
      if (width >= 1280) {
        await expect(details).toBeHidden();
        await expect(dock).toBeVisible();
        continue;
      }
      await expect(dock).toBeHidden();
      await expect(details).toBeVisible();
      await details.click();
      const dialog = page.getByRole("dialog", { name: "Joint Data" });
      await expect(dialog.getByText("No joints loaded")).toBeVisible();
      const close = dialog.getByRole("button", { name: "Close Joint Data" }).last();
      await expect(close).toBeFocused();
      if (width === 1024) {
        await page.keyboard.press("Escape");
        await expect(details).toBeFocused();
      } else {
        await close.click();
      }
      await expect(dialog).toBeHidden();
      await expect(details).toHaveAttribute("aria-expanded", "false");
    }
  });
});
