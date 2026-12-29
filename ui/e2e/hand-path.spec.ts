import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

function report() {
  const page = readFileSync(
    new URL('../../src/shared/python/biomechanics/hand_report.html', import.meta.url),
    'utf8',
  ).replaceAll('\r\n', '\n');
  const script = page.split('<script>')[1].split('</script>')[0];
  const data = [1, 2, 3].map((k) => ({
    source: 'Swing ' + k,
    event: 'Peak',
    calibration: 'Bench',
    world: 'Lab',
    stance_width_m: 0.5,
    event_index: 2,
    stance_index: 0,
    gap_ms: 31,
    sites: {
      left: 'L wrist',
      right: 'R wrist',
      left_foot: 'Left foot',
      right_foot: 'Right foot',
      waist: 'Waist',
      upper: 'Back',
      head: 'Head',
    },
    samples: [k === 1 ? -40.0000000001 : -40, -20, 0, 20, 60].map((time_ms, i) => {
      const x = 0.1 * (i - 1) * k;
      const waist = k === 3 && i === 2 ? null : [0, 0, 1];
      const midpoint = k === 2 && i === 1 ? null : [x, 0.3, 0.6];
      return {
        index: i,
        time_ms,
        waist,
        midpoint,
        left: midpoint && [x - 0.1, 0.3, 0.6],
        right: [x + 0.1, 0.3, 0.6],
        left_foot: [-0.25, 0, 0],
        right_foot: [0.25, 0, 0],
        upper: [0, 0.1, 1.45],
        head: [0, 0.12, 1.75],
        reach_m: waist && midpoint ? Math.hypot(x, 0.3, 0.4) : null,
      };
    }),
    csv: Buffer.from('source,index\r\nTrial ' + k + ',1').toString('base64'),
  }));
  return page
    .replace('@@policy@@', createHash('sha256').update(script).digest('base64'))
    .replace('@@note@@', 'Bench replay')
    .replace('@@study@@', JSON.stringify(data).replaceAll('"', '&quot;'));
}

for (const width of [320, 1250]) {
  test('hand paths use one clock and scale at ' + width + 'px', async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.context().setOffline(true);
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.setContent(report());
    const slider = page.getByLabel('Replay time in milliseconds');
    const move = (ms: number) => slider.fill(String(ms));
    const a = page.locator('#reach-a'),
      b = page.locator('#reach-b');
    await expect(a).toHaveText('51.0 cm');
    await expect(b).toHaveText('53.9 cm');
    await expect(page.locator('#sample-a')).toContainText('Sample 2');
    await expect(page.locator('#scene-a')).toBeVisible();
    const canvas = page.locator('#scene-a');
    const picture = () => canvas.evaluate((el: HTMLCanvasElement) => el.toDataURL());
    const initial = await picture();
    await page.getByRole('button', { name: 'Top' }).click();
    expect(await picture()).not.toEqual(initial);
    await page.getByLabel('Moving waist origin').check();
    await page.getByLabel('Smooth playback').check();
    await move(-10);
    await expect(a).toHaveText('50.2 cm');
    await expect(page.locator('#sample-a')).toContainText('Interpolated');
    await expect(b).toHaveText('—');
    await move(40);
    await expect(a).toHaveText('—');
    await expect(page.locator('#sample-a')).toContainText('Gap');
    await page.getByRole('button', { name: 'Event', exact: true }).click();
    await page.getByLabel('Comparison swing').selectOption({ label: 'Swing 3' });
    await expect(b).toHaveText('—');
    await expect(page.locator('#sample-b')).toContainText('Waist missing');
    await page.getByLabel('Moving waist origin').uncheck();
    await expect(page.locator('#sample-b')).toContainText('Sample 2');
    await page.getByLabel('Smooth playback').uncheck();
    await slider.press('ArrowLeft');
    await expect(a).toHaveText('50.0 cm');
    await page.getByRole('button', { name: 'Play' }).click();
    await expect(a).toHaveText('58.3 cm');
    await expect(page.getByRole('button', { name: 'Play' })).toBeVisible();
    const download = page.waitForEvent('download');
    await page.getByText('CSV B').click();
    expect(readFileSync(await (await download).path(), 'utf8')).toContain('Trial 3');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    expect(errors).toEqual([]);
  });
}

test('retains endpoint samples under timestamp roundoff and swaps rather than overwriting a selection', async ({
  page,
}) => {
  await page.setContent(report());
  const a = page.getByLabel('First swing'),
    b = page.getByLabel('Comparison swing');
  await a.selectOption({ label: 'Swing 2' });
  expect(await b.inputValue()).toBe('0');
  await page.locator('summary').click();
  await expect(page.locator('#details')).toContainText('5 of 5 distances');
  await expect(page.locator('#details')).toContainText('4 of 5 distances');
  await page.getByLabel('Full view').check();
  await page.emulateMedia({ media: 'print' });
  await expect(page.getByRole('button', { name: 'Play' })).toBeHidden();
  await expect(page.locator('#name-a')).toHaveText('A · Swing 2');
});
