import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test, expect } from '@playwright/test';

function example() {
  const template = readFileSync(
    new URL('../../src/shared/python/motion_matching/delivery_strobe.html', import.meta.url),
    'utf8',
  ).replaceAll('\r\n', '\n');
  const script = template.split('<script>')[1].split('</script>')[0];
  const trials = ['Driver', 'Iron'].map((name, k) => ({
    name,
    impact_index: 3,
    gap_ms: 30,
    samples: [-150, -20, -10, 0, 10, 20, 40].map((time_ms, index) => ({
      index,
      time_ms,
      head: index === 2 ? null : [time_ms * 0.04, 0.5, 0.02],
      grip: [0.05, time_ms * 0.01, 0.82],
      span_m: index === 2 ? null : 0.78 - 0.2 * k,
      head_mps: index === 2 || index === 3 ? null : 40,
      grip_mps: 10,
    })),
  }));
  return template
    .replace('@@policy@@', createHash('sha256').update(script).digest('base64'))
    .replace('@@trials@@', JSON.stringify(trials).replaceAll('"', '&quot;'));
}

for (const width of [320, 1200]) {
  test('club delivery strobe, sampling and missing observations at ' + width, async ({ page }) => {
    await page.context().setOffline(true);
    await page.setViewportSize({ width, height: 915 });
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.setContent(example());
    const slider = page.getByLabel('Delivery sample');
    const btn = (name: string) => page.getByRole('button', { name, exact: true });
    const canvas = page.locator('#club');
    const picture = () => canvas.evaluate((el: HTMLCanvasElement) => el.toDataURL());
    const initial = await picture();
    await expect(slider).toHaveValue('3');
    await expect(page.locator('#span')).toHaveText('78.0 cm');
    await expect(page.locator('#head')).toHaveText('—');
    await btn('End').click();
    expect(await picture()).not.toEqual(initial);
    const end = await picture();
    await page.getByLabel('Show ribbon').uncheck();
    expect(await picture()).not.toEqual(end);
    await btn('Previous sample').click();
    await expect(page.locator('#span')).toHaveText('—');
    await expect(page.locator('#grip')).toHaveText('10.0 m/s');
    await expect(page.locator('#coverage')).toContainText('Head missing');
    await btn('Estimated impact').click();
    await expect(slider).toHaveValue('3');
    await btn('Next sample').click();
    await expect(page.locator('#head')).toHaveText('40.0 m/s');
    await page
      .getByRole('combobox', { name: 'Trial', exact: true })
      .selectOption({ label: 'Iron' });
    await expect(slider).toHaveValue('3');
    await expect(page.locator('#span')).toHaveText('58.0 cm');
    await page.getByRole('combobox', { name: 'Window', exact: true }).selectOption('200');
    await slider.fill('0');
    await expect(btn('Previous sample')).toBeDisabled();
    await btn('Play').click();
    await expect(btn('Pause')).toBeVisible();
    await btn('Pause').click();
    const download = page.waitForEvent('download');
    await btn('Save still').click();
    expect((await download).suggestedFilename()).toBe('club-delivery.png');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
    expect(errors).toEqual([]);
  });
}
test('last sample is reachable at playback cadence before looping', async ({ page }) => {
  await page.clock.install();
  await page.setContent(example());
  await page.getByLabel('Delivery sample').fill('5');
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await page.clock.runFor(300);
  expect(await page.getByLabel('Delivery sample').inputValue()).toBe('6');
});
