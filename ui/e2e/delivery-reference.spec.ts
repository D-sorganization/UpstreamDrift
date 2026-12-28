import { expect, test } from '@playwright/test';
import { installLauncherApiMocks } from './support/mockLauncherApi';

for (const width of [320, 1280]) {
  test('keeps the same simulator through delivery adjustments at ' + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    await installLauncherApiMocks(page);
    await page.route('**/impact-explorer-app/**', (route) =>
      route.fulfill({
        contentType: 'text/html',
        body: '<input aria-label="Session" value="">',
      }),
    );
    await page.goto('/tools/impact-explorer?delivery=1&hand=left&club_path_deg=2&face_angle_deg=-1');
    const card = page.getByRole('region', { name: 'Delivery reference' });
    await expect(card.getByText('2° left')).toBeVisible();
    const frame = page.frameLocator('[data-testid="impact-explorer-frame"]');
    const input = frame.getByLabel('Session');
    await input.fill('Trial');
    const shift = card.getByRole('slider', { name: 'Aim shift' });
    await shift.press('ArrowRight');
    await expect(card.getByText('2.5° left')).toBeVisible();
    await expect(card.getByText('0.5° right', { exact: true })).toBeVisible();
    await card.getByRole('button', { name: 'Hide reference' }).click();
    await expect(shift).toBeHidden();
    await expect(input).toHaveValue('Trial');
    await card.getByRole('button', { name: 'Show reference' }).click();
    await expect(shift).toHaveValue('0.5');
    await card.getByRole('button', { name: 'Reset aim' }).click();
    await expect(card.getByText('2° left')).toBeVisible();
    await expect(input).toHaveValue('Trial');
    expect(await card.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
  });
}
