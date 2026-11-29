import { expect, test } from '@playwright/test';
import { datasetFile, syntheticDataset } from './fixtures';

const SCREENS = ['practice', 'live', 'collect', 'train', 'explain', 'explain?sample=A-s0-f0'] as const;

test.use({ viewport: { width: 375, height: 812 } });

test('no screen scrolls sideways at phone width', async ({ page }) => {
  await page.goto('/#/collect');
  await page.getByRole('radio', { name: /Replace my samples/ }).check();
  await page
    .getByTestId('import-dataset')
    .locator('input[type=file]')
    .setInputFiles(datasetFile(syntheticDataset('ABCDEFGHIKLMNOPQRSTUVWY'.split(''), 2, 6)));
  await expect(page.getByText('Imported synthetic.json.')).toBeVisible();
  await page.goto('/#/train');
  await page.getByRole('button', { name: 'Load samples' }).click();
  await page.getByLabel('Epochs').fill('2');
  await page.getByRole('button', { name: 'Start', exact: true }).click();
  await expect(page.getByText(/^done$/)).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Save model' }).click();
  await expect(page.getByText(/\(in use\)/)).toBeVisible();

  for (const screen of SCREENS) {
    await page.goto(`/#/${screen}`);
    await page.waitForTimeout(500);
    if (process.env.SCREENSHOT_DIR) {
      await page.screenshot({
        path: `${process.env.SCREENSHOT_DIR}/${screen.replace(/\W/g, '_')}-375.png`,
        fullPage: true,
      });
    }
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    if (overflow > 0) {
      const wide = await page.evaluate(() =>
        [...document.querySelectorAll('body *')]
          .filter((e) => e.getBoundingClientRect().right > window.innerWidth + 1)
          .slice(0, 5)
          .map((e) => `${e.tagName.toLowerCase()}.${String(e.className)}`),
      );
      console.log(`[overflow] ${screen}: ${wide.join(', ')}`);
    }
    // Walk through every Explain step as well.
    if (screen.includes('sample=')) {
      for (let step = 0; step < 5; step++) {
        await page.getByRole('button', { name: 'Next' }).click();
        const o = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
        expect(o, `explain step ${step + 2} overflows by ${o}px`).toBeLessThanOrEqual(0);
      }
    }
    expect(overflow, `${screen} overflows by ${overflow}px`).toBeLessThanOrEqual(0);
  }
});
