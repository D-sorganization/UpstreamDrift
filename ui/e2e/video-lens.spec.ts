import { expect, test, type Page } from "@playwright/test";
import { installLauncherApiMocks } from "./support/mockLauncherApi";

/** Exercise the actual local decoder with a two-colour recording, no fixture files. */
async function loadClip(page: Page, portrait: boolean) {
  const bytes = await page.evaluate(async (vertical) => {
    const canvas = document.createElement("canvas");
    canvas.width = vertical ? 120 : 240;
    canvas.height = vertical ? 240 : 120;
    const ctx = canvas.getContext("2d")!;
    const stream = canvas.captureStream(30);
    try {
      const recorder = new MediaRecorder(stream, { mimeType: "video/webm;codecs=vp8" });
      const data = new Promise<Blob>((resolve, reject) => {
        recorder.ondataavailable = (event) => resolve(event.data);
        recorder.onerror = () => reject(new Error("Failed to record test clip"));
      });
      recorder.start();
      for (let i = 0; i < 8; i++) {
        ctx.fillStyle = "red";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "blue";
        ctx.fillRect(canvas.width / 2, 0, canvas.width / 2, canvas.height);
        await new Promise(requestAnimationFrame);
      }
      recorder.stop();
      return Array.from(new Uint8Array(await (await data).arrayBuffer()));
    } finally {
      stream.getTracks().forEach((track) => track.stop());
    }
  }, portrait);
  await page.getByTestId("video-file-input").first().setInputFiles({
    name: "split.webm", mimeType: "video/webm", buffer: Buffer.from(bytes),
  });
}

for (const width of [320, 1360]) {
  test.describe(`Detail Lens at ${width}px`, () => {
    test.use({ viewport: { width, height: 800 }, isMobile: width < 500, hasTouch: true });
    test("shows both views and playback together and samples the selected side", async ({ page }) => {
      await installLauncherApiMocks(page);
      await page.route("**/src/**", (route) => route.continue());
      await page.goto("/tools/video-analyzer");
      if (width < 500) await page.getByRole("button", { name: "Controls", exact: true }).click();
      await loadClip(page, width < 500);
      const open = page.getByRole("button", { name: "Detail Lens", exact: true });
      await open.click();
      const dialog = page.getByRole("dialog", { name: "Detail Lens" });
      const full = dialog.getByLabel("Full frame and crop window");
      const detail = dialog.getByLabel("Magnified area");
      await expect(full).toBeVisible();
      await expect(page.locator("video")).toHaveCount(1);
      await expect(dialog.getByRole("button", { name: "Play", exact: true }))
        .toBeInViewport({ ratio: 1, timeout: 2000 });
      const box = (await full.boundingBox())!;
      expect(box.width / box.height).toBeCloseTo(width < 500 ? 0.5 : 2, 2);
      if (width > 500) expect(box.width).toBeGreaterThan(400);
      await full.tap({ position: { x: box.width * 0.75, y: box.height / 2 } });
      const blueMinusRed = () => detail.evaluate((node: HTMLCanvasElement) => {
        const rgba = node.getContext("2d")!.getImageData(node.width / 2, node.height / 2, 1, 1).data;
        return rgba[2] - rgba[0];
      });
      await expect.poll(blueMinusRed).toBeGreaterThan(200);
      await dialog.getByRole("slider", { name: "Horizontal target" }).press("Home");
      await expect.poll(blueMinusRed).toBeLessThan(-200);
      await page.keyboard.press("Escape");
      await expect(open).toBeFocused();
    });
  });
}
