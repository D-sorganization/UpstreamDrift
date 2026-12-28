import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

function study() {
  const page = readFileSync(
    new URL('../../src/motion_capture/reconstruct/event_review.html', import.meta.url),
    'utf8',
  ).replaceAll('\r\n', '\n');
  const script = page.split('<script>')[1].split('</script>')[0];
  const speed = Array.from({ length: 120 }, (_, i) => (i === 100 ? 10 : i < 20 ? 0 : 3));
  const settings = Array.from({ length: 8 }, (_, i) =>
    [50, 100, 150, 200, 250].map((quiet_ms) => ({
      percent: i + 1,
      quiet_ms,
      required: quiet_ms / 10,
      frames: { address: 19, top: 80, peak: 100, finish: 119 },
      ratio: i === 6 ? null : 3.05,
      reasons: i === 6 ? ['top_tie'] : [],
    })),
  ).flat();
  const tests = ['One', 'Two'].map((label, index) => ({
    label,
    speed,
    unit: 'm/s',
    fps: 100,
    start_s: index,
    settings,
  }));
  return page
    .replace('@@digest@@', createHash('sha256').update(script).digest('base64'))
    .replace('@@trials@@', JSON.stringify(tests).replaceAll('"', '&quot;'));
}

for (const width of [320, 1200]) {
  test('inspect accepted and rejected event settings offline at ' + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 850 });
    await page.context().setOffline(true);
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.setContent(study());
    const btn = (name: string) => page.getByRole('button', { name, exact: true });
    const zoom = page.getByText('Zoom to bottom 10%', { exact: true });
    expect((await zoom.boundingBox())?.height).toBeGreaterThanOrEqual(44);
    const initial = btn('5% for 150 ms');
    await expect(initial).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('#ratio')).toHaveText('3.05');
    await initial.press('ArrowDown');
    await page.keyboard.press('ArrowDown');
    await expect(btn('7% for 150 ms')).toBeFocused();
    await expect(page.locator('#ratio')).toHaveText('—');
    await expect(page.locator('#notes')).toContainText(/minimum.*tie/i);
    const comparison = page.getByRole('region', { name: 'All trials' });
    await expect(comparison.getByText('Withheld')).toHaveCount(2);
    await comparison.getByRole('button', { name: 'Two' }).click();
    await expect(page.locator('#ratio')).toHaveText('—');
    await btn('Detector defaults').click();
    await expect(comparison.getByText('3.05')).toHaveCount(2);
    await expect(initial).toHaveAttribute('aria-pressed', 'true');
    await page.getByRole('combobox', { name: 'Trial' }).selectOption({ label: 'Two' });
    const slider = page.getByRole('slider');
    await expect(slider).toHaveValue('80');
    await slider.press('ArrowRight');
    await expect(page.locator('#readout')).toContainText('1.8100 s');
    const download = page.waitForEvent('download');
    await btn('Export CSV').click();
    const csv = readFileSync(await (await download).path(), 'utf8')
      .trim()
      .split(/\r?\n/);
    expect(csv).toHaveLength(81);
    expect(csv[0]).toContain('ratio_to_peak');
    expect(csv[33]).toContain(',,top_tie');
    expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(width);
    expect(errors).toEqual([]);
  });
}
