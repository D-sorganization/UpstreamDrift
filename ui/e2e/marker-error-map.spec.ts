import { expect, test } from '@playwright/test';
import { installLauncherApiMocks } from './support/mockLauncherApi';

test('inspect a marker spike on a narrow display and keyboard-step across a gap', async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 770 });
  await installLauncherApiMocks(page);
  await page.route('**/src/api/**', (route) => route.continue());
  const run = {
    id: '123abc',
    engine: 'sample',
    capture: 'iron',
    lane: 'matched',
    metrics: {},
    gates: [],
    verdict: 'UNVERIFIED',
    capabilities: { has_candidate_npz: true },
  };
  let reads = 0;
  await page.route(
    (url) => url.pathname.startsWith('/api/v1/matched-swings'),
    (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path.endsWith('/matched-swings'))
        return route.fulfill({
          json: { schema_version: 'matched-swing-api/1', runs: [run], total: 1 },
        });
      if (path.endsWith('/123abc/error-map')) {
        reads++;
        return route.fulfill({
          json: {
            id: run.id,
            schema_version: 'marker-error-map/1',
            layout: 'candidate',
            marker_names: ['RShoulderBack', 'LShoulderBack'],
            time_s: [-0.1, 0.08, 0.13, 0.22],
            distances_m: [
              [null, null],
              [0.04, 0],
              [0.03, 0.03],
              [0, 0.01],
            ],
            frame_rms_m: [null, Math.sqrt(0.0008), 0.03, Math.sqrt(0.00005)],
          },
        });
      }
      return route.fulfill({ status: 404, json: {} });
    },
  );
  await page.goto('/tools/matched-swings');
  const map = page.getByRole('region', { name: 'Marker error map' });
  await expect(map).toBeVisible();
  expect(reads).toBe(0);
  await map.getByRole('button', { name: 'Inspect marker errors' }).tap();
  const frame = map.getByRole('slider', { name: 'Recorded frame' });
  await expect(frame).toHaveValue('1');
  expect(reads).toBe(1);
  await map.getByRole('button', { name: /Largest frame RMS/ }).tap();
  await expect(frame).toHaveValue('2');
  await frame.press('Home');
  await expect(map.getByRole('status')).toContainText('unobserved');
  await frame.press('ArrowRight');
  await expect(map.getByRole('status')).toContainText('RShoulderBack · 40 mm');
  const options = map.getByText(/Map options/);
  await options.tap();
  await map.getByLabel('Cell statistic').selectOption('rms');
  await map.getByLabel('Color ceiling').selectOption('25');
  await map.getByRole('searchbox').fill('left');
  await expect(map.getByText('No marker matches this search.')).toBeVisible();
  await map.getByRole('button', { name: /Largest distance/ }).tap();
  await expect(map.getByRole('button', { name: /Select LShoulderBack/ })).toBeVisible();
  expect(await map.evaluate((node) => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1);
  await options.tap();
  await expect(map.getByText(/RMS · 96 bins/)).toBeVisible();
  await expect(frame).toHaveValue('1');
});
