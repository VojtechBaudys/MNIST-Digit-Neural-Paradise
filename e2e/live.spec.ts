import { expect, test } from '@playwright/test';
import { modelFile } from './fixtures';

test('live shows the chosen model and its predictions for every class', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));

  await page.goto('/#/live');
  await expect(page.getByText('No model yet.')).toBeVisible();
  await expect(page.getByRole('combobox', { name: 'Model' })).toHaveCount(0);

  await page.getByRole('navigation').getByRole('link', { name: 'Train' }).click();
  const importModel = page.getByText('Import model').locator('input[type=file]');
  await importModel.setInputFiles(modelFile('abc', ['A', 'B', 'C']));
  await expect(page.getByText('abc (in use)')).toBeVisible();
  await importModel.setInputFiles(modelFile('mine', ['D', 'custom:wave', 'none']));
  await expect(page.getByText('mine (in use)')).toBeVisible();

  await page.getByRole('navigation').getByRole('link', { name: 'Live' }).click();
  const bars = page.getByRole('list', { name: 'All predictions' });
  await expect(bars.getByRole('listitem')).toHaveText([/^D/, /^wave/, /^none/]);

  await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: 'abc' });
  await expect(bars.getByRole('listitem')).toHaveCount(3);
  await expect(bars).toContainText('A');

  // The fake camera shows no hand.
  await page.getByRole('button', { name: 'Start camera' }).click();
  await expect(page.getByTestId('live-status')).toHaveText('No hand in view.', { timeout: 30_000 });
  expect(errors).toEqual([]);
});
