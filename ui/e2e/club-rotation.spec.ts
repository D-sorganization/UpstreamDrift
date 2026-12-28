import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

function example() {
  const template = readFileSync(
    new URL('../../src/shared/python/motion_matching/club_rotation_view.html', import.meta.url),
    'utf8',
  ).replaceAll('\r\n', '\n');
  const script = template.split('<script>')[1].split('</script>')[0];
  const rows = Array.from({ length: 101 }, (_, i) => [
    1 + i / 500, 5, -3, 4,
    ...(i === 49 ? [null, null, null] : i === 51 ? [26, 24, 10] : [13, 12, 5]),
  ]);
  const trial = { rows, reference: 0, sample: 50, stepLimit: 0.003, title: 'Rotation' };
  return template
    .replace('@@digest@@', createHash('sha256').update(script).digest('base64'))
    .replace('@@trial@@', JSON.stringify(trial).replaceAll('"', '&quot;'));
}

for (const width of [320, 1200]) {
  test('inspect, pin and export a rotation window offline at ' + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 880 });
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.context().setOffline(true);
    await page.setContent(example());
    const slider = page.getByRole('slider', { name: 'Sample' });
    await expect(slider).toHaveValue('50');
    await expect(page.locator('#head-total')).toHaveText('13.00');
    await expect(page.locator('#grip-axial')).toHaveText('−3.00');
    // The grip is constant. The diagram should keep the same length when
    // the head doubles in speed or its rate disappears during a gap.
    const grip = page.locator('#vectors circle').last();
    const span = await grip.getAttribute('cx');
    await slider.press('ArrowRight');
    expect(await grip.getAttribute('cx')).toBe(span);
    await slider.press('ArrowLeft');
    await page.getByRole('button', { name: 'Pin sample' }).click();
    await slider.press('ArrowLeft');
    await expect(page.locator('#head-total')).toHaveText('—');
    expect(await grip.getAttribute('cx')).toBe(span);
    await expect(page.locator('#grip-total')).toHaveText('5.00');
    await expect(page.locator('#cursor')).toContainText('−2.00 ms');
    await expect(page.getByRole('button', { name: 'Pin sample' })).toBeDisabled();
    await page.getByLabel('Units').selectOption('deg');
    await expect(page.locator('#grip-total')).toHaveText('286.48');
    await page.getByLabel('Window').selectOption('40');
    await page.getByRole('button', { name: 'Return to pin' }).click();
    await expect(slider).toHaveValue('50');
    await expect(page.locator('#head-total')).toHaveText('744.85');
    const downloading = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Export CSV' }).click();
    const csv = readFileSync(await (await downloading).path(), 'utf8').trim().split(/\r?\n/);
    expect(csv[0]).toContain('head_total_deg_s');
    expect(csv).toHaveLength(22);
    expect(csv[10].split(',').slice(-3)).toEqual(['', '', '']);
    expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(width);
    expect(errors).toEqual([]);
  });
}
