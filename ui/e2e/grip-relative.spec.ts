import { expect, test } from '@playwright/test';
import { installLauncherApiMocks } from './support/mockLauncherApi';

test('only complete club recordings offer the comparison and Escape restores focus', async ({
  page,
}) => {
  await installLauncherApiMocks(page);
  await page.route('**/src/api/**', (route) => route.continue());
  const names = [
    'Marker_2:2:1',
    'Marker_2:2:2',
    'Marker_2:2:3',
    'Marker_3:3:1',
    'Marker_3:3:2',
    'Marker_3:3:3',
  ];
  const recording = {
    name: 'driver',
    source_type: 'c3d',
    total_frames: 2,
    joint_names: names,
    duration_seconds: 0.02,
    frame_rate: 100,
  };
  const start = {
    time_s: 0,
    offset_m: 0,
    axial_m: 0,
    transverse_m: 0,
    angle_rad: 0,
    grip_rms_m: 0,
    head_rms_m: 0,
  };
  let reads = 0;
  await page.route(
    (url) => url.pathname.startsWith('/api/tools/motion-capture/'),
    (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path.endsWith('/sources'))
        return route.fulfill({
          json: [{ id: 'c3d', name: 'Optical', type: 'c3d', available: true }],
        });
      if (path.endsWith('/recordings'))
        return route.fulfill({
          json: [{ ...recording, name: 'partial', joint_names: names.slice(0, 5) }, recording],
        });
      if (path.includes('/frame/'))
        return route.fulfill({ json: { timestamp: 0, frame_index: 0, joints: [] } });
      if (path.endsWith('/grip-relative')) {
        reads++;
        return route.fulfill({
          json: {
            schema_version: 'grip-relative/1',
            reference: 0,
            span_m: 0.9,
            samples: [start, { ...start, time_s: 0.01, offset_m: 0.001, axial_m: 0.001 }],
          },
        });
      }
      return route.fulfill({ json: [] });
    },
  );
  await page.goto('/tools/motion-capture');
  const trigger = page.getByRole('button', { name: 'Compare grip and head' });
  async function select(name: string) {
    await page.getByRole('button', { name: 'Capture Controls', exact: true }).tap();
    const drawer = page.getByRole('dialog', { name: 'Capture Controls' });
    await drawer.getByText(name, { exact: true }).tap();
    await drawer.getByRole('button', { name: 'Close Capture Controls' }).last().tap();
  }
  await select('partial');
  await expect(trigger).toHaveCount(0);
  await select('driver');
  await expect(trigger).toBeVisible();
  expect(reads).toBe(0);
  await trigger.tap();
  const dialog = page.getByRole('dialog', { name: 'Grip and head motion' });
  const frame = dialog.getByLabel('Cluster frame');
  await expect(frame).toHaveValue('1');
  expect(reads).toBe(1);
  await frame.press('ArrowLeft');
  await expect(frame).toHaveValue('0');
  await expect(dialog.getByRole('status')).toContainText('Head offset · 0 mm');
  expect(await dialog.evaluate((node) => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(
    1,
  );
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(trigger).toBeFocused();
});
