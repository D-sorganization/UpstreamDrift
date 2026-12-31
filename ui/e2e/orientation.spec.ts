import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

function report() {
  const template = readFileSync(
    new URL('../../src/shared/python/biomechanics/orientation_report.html', import.meta.url),
    'utf8',
  ).replaceAll('\r\n', '\n');
  const script = template.split('<script>')[1].split('</script>')[0];
  const trials = [1, 2, 3].map((i) => {
    const row = {
      time_ms: [-20, -10, 0, 10, 20],
      degrees: [30 * i, null, 0, 5 * i, 7 * i],
      anchor_ms: 0,
      max_gap_ms: 15,
      reason: null,
    };
    return {
      source: 'Swing ' + i,
      calibration: 'bench',
      world: 'lab',
      traces: [
        [row, { ...row, anchor_ms: 10, degrees: [40 * i, null, 5 * i, 0, 2 * i] }],
        [
          {
            ...row,
            anchor_ms: null,
            reason: 'Missing segment: base',
            degrees: [null, null, null, null, null],
          },
          row,
        ],
      ],
    };
  });
  const study = {
    trials,
    views: ['Arm', 'Relative'],
    anchors: [0, 10],
    window: [-20, 20],
    event: 'Test reference',
  };
  return template
    .replace('@@policy@@', createHash('sha256').update(script).digest('base64'))
    .replace('@@note@@', 'Synthetic')
    .replace('@@study@@', JSON.stringify(study).replaceAll('"', '&quot;'));
}

for (const width of [320, 1200]) {
  test('compares orientation samples offline at ' + width + 'px', async ({ page }) => {
    await page.setViewportSize({ width, height: 810 });
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.context().setOffline(true);
    await page.setContent(report());
    const a = page.locator('#value-a'),
      b = page.locator('#value-b');
    await expect(a).toHaveText('0.0°');
    await expect(page.locator('#plot .run')).toHaveCount(4);
    const plot = page.locator('#plot');
    await expect(plot).toHaveAttribute('viewBox', /^0 0 /);
    await expect(plot.getByText('180°')).toBeVisible();
    await page.getByLabel('Fit chart').check();
    await expect(plot.getByText('60°')).toBeVisible();
    await expect(plot.getByText('180°')).toHaveCount(0);
    await page.emulateMedia({ media: 'print' });
    await expect(page.getByText(/Drag across/)).toBeHidden();
    await expect(page.locator('#selection')).toContainText('Arm');
    await page.emulateMedia({ media: 'screen' });
    const slider = page.getByRole('slider');
    await slider.press('End');
    await expect(a).toHaveText('7.0°');
    await expect(b).toHaveText('14.0°');
    await page.getByLabel('Comparison swing').selectOption({ label: 'Swing 3' });
    await expect(b).toHaveText('21.0°');
    await page.getByLabel('Measure from').selectOption({ index: 1 });
    await expect(b).toHaveText('6.0°');
    await slider.press('Home');
    await slider.press('ArrowRight');
    await expect(a).toHaveText('—');
    await page.getByLabel('Measure from').selectOption({ index: 0 });
    await page.getByLabel('Segment view').selectOption({ label: 'Relative' });
    await expect(page.getByText(/Missing segment: base/).first()).toBeVisible();
    await expect(page.locator('#plot .run')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Play' })).toBeDisabled();
    await page.getByLabel('Segment view').selectOption({ label: 'Arm' });
    await page.getByRole('button', { name: 'Go to event' }).click();
    await expect(a).toHaveText('0.0°');
    await page.getByRole('button', { name: 'Play' }).click();
    await expect(a).toHaveText('7.0°');
    const download = page.waitForEvent('download');
    await page.getByText('Export CSV').click();
    const path = await (await download).path();
    const csv = readFileSync(path, 'utf8').trimEnd().split(/\r?\n/);
    expect(csv).toHaveLength(11);
    expect(csv[10]).toContain('Swing 3');
    expect(csv[10]).toMatch(/,21$/);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    expect(errors).toEqual([]);
  });
}
