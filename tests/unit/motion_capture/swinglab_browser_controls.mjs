/** V3 starts collapsed; analytics tests opt into the controls they exercise. */
export async function openAnalysisControls(page) {
  const toggle = page.locator('#toggle');
  if (await toggle.getAttribute('aria-expanded') !== 'true') await toggle.click();
  const drawer = page.locator('#drawer');
  if (await page.evaluate(() => innerWidth > 720) && !await drawer.evaluate(node => node.open))
    await page.locator('#drawer summary').click();
}

/** Pixel comparisons start after panel layout and backing-buffer resizing settle. */
export async function settleViewer(page) {
  await page.waitForFunction(() => {
    const canvas = document.getElementById('scene');
    return canvas.width === Math.floor(canvas.clientWidth * devicePixelRatio)
      && canvas.height === Math.floor(canvas.clientHeight * devicePixelRatio);
  });
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}
