import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

// Load the packaged template, with the same content policy as the exporter.
// Synthetic samples keep this browser suite independent of Python or C3D extras.
const template = readFileSync(
  new URL('../../src/shared/python/motion_matching/waist_report.html', import.meta.url),
  'utf8',
).replaceAll('\r\n', '\n');

function report() {
  const script = template.split('<script>')[1].split('</script>')[0];
  const trials = [1, 4].map((scale) => ({
    name: 'Trial ' + scale,
    address: 10,
    top: 12,
    impact: 14,
    time_s: [0, 0.08, 0.16, 0.24, 0.32],
    width_mm: 480,
    side_mm: [[0, 0, 0], [10, 20, 5], [40 * scale, 20, -7], [30, 15, -5], null],
    rear_mm: [[0, 0, 0], [20, -10, 20], null, [0, 20, 10], [-8, 12, 3]],
    csv: Buffer.from('frame,time_s\n10,0').toString('base64'),
  }));
  return template
    .replace('@@policy@@', createHash('sha256').update(script).digest('base64'))
    .replaceAll('@@title@@', 'Waist paths')
    .replace('@@note@@', 'Synthetic')
    .replace('@@recordings@@', JSON.stringify(trials).replaceAll('"', '&quot;'));
}

for (const width of [320, 1200]) {
  test(`waist paths share recorded events, gaps and scales at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.context().setOffline(true);
    await page.setContent(report());

    const svg = page.getByRole('img');
    await expect(svg).toHaveCount(3);
    const sample = page.getByRole('slider');
    await expect(sample).toHaveValue('2');
    await expect(page.locator('#side b')).toHaveText(['+40.0', '+20.0', '−7.0']);
    await expect(page.locator('#rear b')).toHaveText(['—', '—', '—']);
    await expect(page.locator('.rear-cursor:visible')).toHaveCount(0);
    await expect(page.locator('.side-cursor:visible')).toHaveCount(3);

    const horizontalZero = svg.first().locator('line[stroke-width="1.25"]').first();
    const original = await horizontalZero.getAttribute('x1');
    await page.getByLabel('Recording').selectOption('1');
    await expect(horizontalZero).toHaveAttribute('x1', String(original));
    await page.getByLabel('Recording').selectOption('0');
    await page.getByRole('combobox', { name: 'Scale' }).selectOption('one');
    await expect(horizontalZero).not.toHaveAttribute('x1', String(original));

    await page.getByLabel('Interval').selectOption('down');
    await expect(sample).toHaveAttribute('min', '2');
    await page.getByLabel('Next sample').click();
    await expect(sample).toHaveValue('3');
    await page.getByRole('button', { name: 'Address' }).click();
    await expect(sample).toHaveValue('0');
    await expect(page.getByLabel('Interval')).toHaveValue('all');
    await page.getByLabel('Replay speed').selectOption('.05');
    await page.getByRole('button', { name: 'Play', exact: true }).click();
    await page.getByRole('button', { name: 'Pause' }).click();
    await page.getByRole('button', { name: 'Est. impact' }).click();
    await expect(page.locator('#side b')).toHaveText(['—', '—', '—']);
    await expect(page.locator('#rear b')).toHaveText(['−8.0', '+12.0', '+3.0']);
    expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(width);
    await page.emulateMedia({ media: 'print' });
    await expect(page.getByText('Tap a trace', { exact: false })).toBeHidden();
    await expect(page.locator('#selection')).toContainText('Trial 1');
    await expect(sample).toBeHidden();
    await expect(svg.first()).toBeVisible();
    expect(errors).toEqual([]);
  });
}
