import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';

const read = (path: string) =>
  readFileSync(new URL(path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const source = '../../src/shared/python/reporting/swing_report/portfolio';

/** The offline page as portfolio.py writes it, around the synthetic fixture. */
function offlinePage() {
  const renderer = [read(`${source}_parts.mjs`), read(`${source}.mjs`)]
    .join('\n')
    .replace(/^import \{[^}]*\} from '\.\/portfolio_parts\.mjs';$/m, '')
    .replace(/^export (?=function|const)/gm, '');
  const script = `${renderer}\nmountPortfolio(document.getElementById('app'), JSON.parse(document.getElementById('page').textContent), { links: true });\n`;
  const tokens: Record<string, string> = {
    policy: createHash('sha256').update(script).digest('base64'),
    style: read(`${source}.css`),
    script,
    page: read('../src/components/analysis/swingReport/fixtures/portfolioPage.json'),
  };
  return read(`${source}.html`).replace(/@@([a-z]+)@@/g, (_, name: string) => tokens[name]);
}

const fits = (page: Page) =>
  page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);

for (const [width, height] of [[1280, 900], [390, 844]]) {
  test(`reviews a portfolio offline at ${width}x${height}`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    const problems: string[] = [];
    page.on('pageerror', (error) => problems.push(error.message));
    page.on('console', (message) => {
      if (message.type() === 'error') problems.push(message.text());
    });
    await page.context().setOffline(true);
    await page.setContent(offlinePage());
    await expect(page.getByRole('heading', { name: 'Swing Cards' })).toBeVisible();
    expect(await fits(page)).toBe(true);

    await page.getByRole('link', { name: /^Before/ }).click();
    const drawn = page.locator('canvas');
    const atImpact = await drawn.screenshot();
    const jump = page.getByRole('group', { name: 'Jump to Event' });
    await jump.getByRole('button', { name: 'Top' }).click();
    expect((await drawn.screenshot()).equals(atImpact)).toBe(false);

    const plot = page.getByRole('img', { name: /^Kinematic Sequence/ });
    await plot.scrollIntoViewIfNeeded();
    const box = (await plot.boundingBox())!;
    await plot.click({ position: { x: box.width * 0.6, y: box.height * 0.6 } });
    await expect(page.locator('.sp-tip')).toContainText('Club');
    await expect(jump.getByRole('button', { name: 'Top' })).toHaveAttribute('aria-pressed', 'false');
    const names = await page.getByRole('tab').allTextContents();
    expect(names).toHaveLength(9);
    for (const name of names) {
      await page.getByRole('tab', { name, exact: true }).click();
      await expect(page.getByRole('tabpanel')).not.toBeEmpty();
      expect(await fits(page), name).toBe(true);
    }

    await page.getByRole('link', { name: /Portfolio/ }).click();
    await page.getByRole('link', { name: /^After minus Before/ }).click();
    await expect(page.locator('canvas')).toHaveCount(2);
    await page.getByLabel('Curve').selectOption('lead_flexion');
    await expect(page.locator('.sp-gate-strong')).toHaveCount(2);
    await page.getByRole('button', { name: 'Play' }).click();
    await expect(page.locator('output')).not.toHaveText('0.0 ms');
    expect(await fits(page)).toBe(true);
    expect(problems).toEqual([]);
  });
}
