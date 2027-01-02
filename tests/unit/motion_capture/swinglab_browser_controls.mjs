/** Wait for the viewer's first completed WebGL paint before timing interactions. */
export async function readyViewer(page) {
  await page.locator('#startup').waitFor({state:'detached'});
  await settleViewer(page);
}

/** Strict pixel comparisons start after panel and backing-buffer resizing settle. */
export async function settleViewer(page) {
  await page.waitForFunction(() => {
    const canvas = document.getElementById('scene');
    return canvas.width === Math.floor(canvas.clientWidth * devicePixelRatio)
      && canvas.height === Math.floor(canvas.clientHeight * devicePixelRatio);
  });
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}
