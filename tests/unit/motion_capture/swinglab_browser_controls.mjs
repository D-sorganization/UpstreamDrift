/** V3 starts collapsed; analytics tests opt into the controls they exercise. */
export async function openAnalysisControls(page) {
  await readyViewer(page);
  const toggle = page.locator('#toggle');
  if (await toggle.getAttribute('aria-expanded') !== 'true') await toggle.click();
  const drawer = page.locator('#drawer');
  if (await page.evaluate(() => innerWidth > 720) && !await drawer.evaluate(node => node.open))
    await page.locator('#drawer summary').click();
}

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
/** Reuse a prebuilt test bundle when supplied by pytest, else build directly. */
export function resolveSwingLabHtml(buildSwingLabHtml, options = {}) {
  const prebuilt = process.env.SWINGLAB_TEST_HTML;
  return prebuilt || buildSwingLabHtml(options);
}
