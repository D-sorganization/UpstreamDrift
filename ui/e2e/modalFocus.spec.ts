import { test, expect } from '@playwright/test';
import { buildSync } from 'esbuild';

// Exercise the shared utilities without depending on any prototype route.
const fixture = buildSync({
  entryPoints: ['e2e/modalFixture.tsx'],
  bundle: true,
  write: false,
  jsx: 'automatic',
}).outputFiles[0].text;

for (const width of [390, 1280]) {
  test('nested dialog restores keyboard focus at ' + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.addScriptTag({ content: fixture });
    const opener = page.getByRole('button', { name: 'Lesson' });
    await expect(opener).toBeFocused();
    await page.keyboard.press('Shift+Tab');
    await expect(page.getByText('More')).toBeFocused();
    await page.keyboard.press('Tab');
    await expect(opener).toBeFocused();

    for (const key of ['Enter', 'Escape']) {
      await page.keyboard.press('Enter');
      await expect(page.getByRole('button', { name: 'Done' })).toBeFocused();
      await page.keyboard.press(key);
      await expect(opener).toBeFocused();
    }
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
  });
}
