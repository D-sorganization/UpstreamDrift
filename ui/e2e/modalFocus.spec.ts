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

test('modal stack handles portaled child, nested plain dialog, and body focus on Escape', async ({
  page,
}) => {
  await page.evaluate(() => {
    (window as { __MODAL_FIXTURE_MODE__?: string }).__MODAL_FIXTURE_MODE__ =
      'audit';
  });
  await page.addScriptTag({ content: fixture });

  const openControls = page.getByRole('button', { name: 'Open Controls' });
  await openControls.click();
  await expect(page.getByRole('dialog', { name: 'Parent' })).toBeVisible();

  // Portaled child open, focus moved back to parent -> Escape closes child only.
  await page.getByRole('button', { name: 'Open Portaled' }).click();
  await expect(
    page.getByRole('dialog', { name: 'Portaled Child' }),
  ).toBeVisible();
  await page.getByRole('button', { name: 'Open Portaled' }).focus();
  await page.keyboard.press('Escape');
  await expect(
    page.getByRole('dialog', { name: 'Portaled Child' }),
  ).toHaveCount(0);
  await expect(page.getByRole('dialog', { name: 'Parent' })).toBeVisible();

  // Nested role="dialog" without aria-modal: focus inside child must not close parent.
  await page.getByRole('button', { name: 'Open Plain Nested' }).click();
  await page.getByRole('button', { name: 'Plain Child Btn' }).focus();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog', { name: 'Parent' })).toBeVisible();
  await page.getByRole('button', { name: 'Plain Child Btn' }).click();

  // Clicking plain text moves focus to body; Escape still closes the parent dialog.
  await page.getByTestId('plain-text').click();
  await expect
    .poll(() => page.evaluate(() => document.activeElement?.tagName))
    .toBe('BODY');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog', { name: 'Parent' })).toHaveCount(0);
  await expect(openControls).toBeFocused();
});

for (const [label, buttonName] of [
  ['removed', 'Remove Opener'],
  ['disabled', 'Disable Opener'],
  ['hidden', 'Hide Opener'],
  ['inert', 'Inert Opener'],
] as const) {
  test(`restores focus to fallback instead of body when opener is ${label}`, async ({
    page,
  }) => {
    await page.evaluate(() => {
      (window as { __MODAL_FIXTURE_MODE__?: string }).__MODAL_FIXTURE_MODE__ =
        'audit';
    });
    await page.addScriptTag({ content: fixture });

    await page.getByRole('button', { name: 'Open Controls' }).focus();
    await page.getByRole('button', { name: 'Open Controls' }).click();
    await page.getByRole('button', { name: buttonName }).click();
    await page.keyboard.press('Escape');

    await expect(page.getByRole('dialog', { name: 'Parent' })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Fallback' })).toBeFocused();
  });
}

test('focus trap skips open nested native and aria-modal dialogs and closed details', async ({
  page,
}) => {
  await page.evaluate(() => {
    (window as { __MODAL_FIXTURE_MODE__?: string }).__MODAL_FIXTURE_MODE__ =
      'audit';
  });
  await page.addScriptTag({ content: fixture });

  await page.getByRole('button', { name: 'Open Controls' }).click();
  await page.getByRole('button', { name: 'Show Open Native' }).click();
  await page.getByRole('button', { name: 'Show Aria Modal Child' }).click();

  const first = page.getByRole('button', { name: 'Open Portaled' });
  await first.focus();
  await page.keyboard.press('Shift+Tab');
  await expect(page.getByText('More')).toBeFocused();
});

test('nativeDialogRef guards pre-opened non-modal and detached dialogs without throwing', async ({
  page,
}) => {
  const errors: Error[] = [];
  page.on('pageerror', (err) => errors.push(err));

  await page.evaluate(() => {
    (window as { __MODAL_FIXTURE_MODE__?: string }).__MODAL_FIXTURE_MODE__ =
      'audit';
  });
  await page.addScriptTag({ content: fixture });

  await page.getByRole('button', { name: 'Mount Pre-Opened Native' }).click();
  await expect(page.getByRole('button', { name: 'Already Open' })).toBeVisible();

  await page.getByRole('button', { name: 'Mount Detached Native' }).click();
  await expect(page.getByTestId('detached-ok')).toBeVisible();
  expect(errors).toEqual([]);
});
