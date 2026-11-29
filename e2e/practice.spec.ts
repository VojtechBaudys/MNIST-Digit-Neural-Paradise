import { expect, test } from '@playwright/test';
import { datasetFile, syntheticDataset } from './fixtures';

const LETTERS = 'ABCDEFGHIKLMNOPQRSTUVWY'.split('');

test('practice runs with a self-trained model and ignores frames without a hand', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));

  await page.goto('/#/practice');
  await expect(page.getByText('There is no model that knows ISL letters yet.')).toBeVisible();

  // Record (import) all 23 letters plus none, train and save a model.
  await page.getByRole('navigation').getByRole('link', { name: 'Collect' }).click();
  await page.getByRole('radio', { name: /Replace my samples/ }).check();
  await page
    .getByTestId('import-dataset')
    .locator('input[type=file]')
    .setInputFiles(datasetFile(syntheticDataset([...LETTERS, 'none'], 2, 10)));
  await expect(page.getByText('Imported synthetic.json.')).toBeVisible();
  await page.getByRole('navigation').getByRole('link', { name: 'Train' }).click();
  await page.getByRole('button', { name: 'Load samples' }).click();
  await page.getByLabel('Epochs').fill('20');
  await page.getByRole('button', { name: 'Start', exact: true }).click();
  await expect(page.getByText(/^done$/)).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Save model' }).click();
  await expect(page.getByText(/\(in use\)/)).toBeVisible();

  await page.getByRole('navigation').getByRole('link', { name: 'Practice' }).click();
  await expect(page.getByText(/Your model knows 23 letters/)).toBeVisible();
  await page.getByRole('button', { name: 'Start practice' }).click();
  const target = page.getByLabel(/^Target letter [A-Z]$/);
  await expect(target).toBeVisible();
  const first = await target.textContent();
  expect(LETTERS).toContain(first);

  // Skip moves to another letter.
  await page.getByRole('button', { name: 'Skip' }).click();
  await expect(target).not.toHaveText(first ?? '');

  // The fake camera shows no hand: the state says so and no attempt is counted.
  await page.getByRole('button', { name: 'Start camera' }).click();
  await expect(page.getByTestId('practice-status')).toHaveText('No hand in view.', { timeout: 30_000 });
  await expect(page.getByText(/0 practised/)).toBeVisible();

  // Results survive a reload.
  await page.reload();
  await expect(page.getByRole('table')).toContainText('Letter');
  expect(errors).toEqual([]);
});
