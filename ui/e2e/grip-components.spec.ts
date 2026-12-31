import { expect, test } from '@playwright/test';
import type { MatchedSwingRun } from '../src/api/matchedSwings';
import type { GripWrenchResponse } from '../src/api/gripWrench';
import { installLauncherApiMocks } from './support/mockLauncherApi';

const run: MatchedSwingRun = {
  id: 'synthetic',
  engine: 'drake',
  lane: 'matched',
  capture: 'driver',
  candidate_sha256: null,
  receipt_sha256: 'fixture',
  horizon_s: 0.1,
  verdict: 'PASSED',
  metrics: {},
  capabilities: {
    has_candidate_npz: false,
    has_video_export: false,
    has_animation_gif: false,
    has_parity_report: false,
    candidate_profile: 'kinematic',
    horizon_s: 0.1,
  },
};

// A quarter turn about Z changes the reported components while preserving length.
const z = [0, 0, null, 0];
const magnitude = [3, 3, null, 3];
const loads: GripWrenchResponse = {
  run_id: run.id,
  available: true,
  time_s: [0, 0.01, 0.08, 0.1],
  events: { impact: 0.011 },
  split_method: 'allocation',
  traces: {
    couple_nm: { x: z, y: [3, -3, null, 3], z, magnitude },
    couple_local_nm: { x: [3, -3, null, 3], y: z, z, magnitude },
  },
};

for (const width of [320, 1280]) {
  test('steps and scrubs signed components on the run clock at ' + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 880 });
    await installLauncherApiMocks(page);
    // The shared API wildcard also matches Vite source imports under /src/api/.
    await page.route('**/src/api/**', (route) => route.continue());
    await page.route('**/api/v1/matched-swings*', (route) =>
      route.fulfill({ json: { schema_version: 'matched-swing-api/1', total: 1, runs: [run] } }),
    );
    await page.route('**/api/analysis/grip-wrench*', (route) => route.fulfill({ json: loads }));
    await page.goto('/tools/matched-swings');
    const mobile = width < 1024;
    if (mobile) await page.getByRole('button', { name: 'Details', exact: true }).click();
    const panel = (mobile ? page.getByRole('dialog', { name: 'Details' }) : page)
      .getByTestId('grip-wrench-charts');
    await panel.getByText('Signed Grip Components').click();
    const slider = panel.getByRole('slider', { name: 'Grip Sample' });
    await expect(slider).toHaveValue('1');
    await expect(panel.getByRole('img', { name: 'Y · −3 N·m' })).toBeVisible();
    await panel.getByLabel('Couple frame').selectOption('club');
    await expect(panel.getByRole('img', { name: 'X · −3 N·m' })).toBeVisible();
    await slider.press('ArrowRight');
    await expect(panel.getByText('Gap', { exact: true })).toHaveCount(3);
    const strip = panel.getByRole('img', { name: 'X · Gap' });
    // At 30 ms the nearest sample is the second, even though the third is a gap.
    const span = await strip.evaluate((svg) => svg.getBoundingClientRect().width);
    await strip.click({ position: { x: span * 0.3, y: 30 } });
    await expect(slider).toHaveValue('1');
    expect(await panel.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  });
}
