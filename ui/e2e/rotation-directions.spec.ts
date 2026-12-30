import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test, expect } from '@playwright/test';

function fixture() {
  const html = readFileSync(
    new URL('../../src/shared/python/biomechanics/direction_report.html', import.meta.url),
    'utf8',
  ).replaceAll('\r\n', '\n');
  const script = html.split('<script>')[1].split('</script>')[0];
  const model = {
    event: 'Manual pin',
    maxStep: 12,
    window: [-20, 20],
    pairs: [
      ['Body', 'Waist', 'Back'],
      ['Club', 'Back', 'Club'],
    ],
    trials: ['Reference', 'Second', 'Third'].map((source, k) => ({
      source,
      world: 'lab',
      calibration: 'test',
      views: [0, 1].map((j) =>
        [-20, -10, 0, 10, 20].map((time_ms, index) => {
          const gap = index === 1;
          const speed = index === 3 ? 25 : 300;
          const angle = 90 + 10 * k - 30 * j;
          return {
            index,
            time_ms,
            first_dps: gap ? null : speed,
            second_dps: gap ? null : speed,
            speed_gap_dps: gap ? null : 0,
            relative_dps: gap ? null : 2 * speed * Math.sin((angle * Math.PI) / 360),
            angle_deg: gap ? null : angle,
          };
        }),
      ),
    })),
  };
  return html
    .replace('@@hash@@', createHash('sha256').update(script).digest('base64'))
    .replace('@@model@@', JSON.stringify(model).replaceAll('"', '&quot;'));
}

for (const width of [320, 1250]) {
  test(
    'inspects direction gaps and threshold changes offline at ' + width + 'px',
    async ({ page }) => {
      await page.setViewportSize({ width, height: 850 });
      const errors: string[] = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await page.context().setOffline(true);
      await page.setContent(fixture());
      const a = page.locator('#a'),
        b = page.locator('#b');
      await expect(a).toContainText('90.0°');
      await expect(a).toContainText('424.3°/s');
      await expect(b).toContainText('100.0°');
      await page.getByLabel('Comparison').selectOption({ index: 2 });
      await expect(b).toContainText('110.0°');
      await page.getByLabel('Segment pair').selectOption({ index: 1 });
      await expect(b).toContainText('80.0°');
      const axis = page.locator('#plot');
      await expect(axis).toContainText('180°');
      await page.getByLabel('Angle scale').selectOption('fit');
      await expect(axis).toContainText('80°');
      await expect(axis).not.toContainText('180°');
      await page.getByRole('combobox', { name: 'Trace', exact: true }).selectOption('relative_dps');
      await expect(page.getByLabel('Angle scale')).toBeDisabled();
      const slider = page.getByRole('slider');
      await slider.press('ArrowRight');
      await expect(a).toContainText('Below floor');
      await page.getByLabel('Speed floor').selectOption('0');
      await expect(a).toContainText('60.0°');
      await slider.press('Home');
      await slider.press('ArrowRight');
      await expect(a).toContainText('No paired rate');
      await expect(a.locator('svg line')).toHaveCount(0);
      await page.getByRole('button', { name: 'Event', exact: true }).click();
      await expect(a).toContainText('60.0°');
      await page.getByRole('button', { name: 'Play' }).click();
      await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible();
      await page.getByRole('button', { name: 'Pause' }).click();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
        true,
      );
      expect(errors).toEqual([]);
    },
  );
}
