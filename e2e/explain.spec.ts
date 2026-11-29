import { expect, test, type Page } from '@playwright/test';
import { datasetFile, syntheticDataset } from './fixtures';

const parse = (text: string | null) => Number.parseFloat((text ?? '').replaceAll('−', '-'));

async function trainAndSave(page: Page) {
  await page.goto('/#/collect');
  await page.getByRole('radio', { name: /Replace my samples/ }).check();
  await page
    .getByTestId('import-dataset')
    .locator('input[type=file]')
    .setInputFiles(datasetFile(syntheticDataset(['A', 'B', 'C', 'D'])));
  await expect(page.getByText('Imported synthetic.json.')).toBeVisible();

  await page.getByRole('link', { name: 'Train' }).click();
  await page.getByRole('button', { name: 'Load samples' }).click();
  await expect(page.getByText('400 samples in 4 classes')).toBeVisible();
  // A short, gentle run keeps the model unsure, so one update step visibly changes the loss.
  await page.getByLabel('Epochs').fill('2');
  await page.getByLabel('Learning rate').fill('0.001');
  await page.getByRole('button', { name: 'Start', exact: true }).click();
  await expect(page.getByText(/^done$/)).toBeVisible({ timeout: 30_000 });
  await page.getByRole('button', { name: 'Save model' }).click();
  await expect(page.getByText(/\(in use\)/)).toBeVisible();
}

test('explains a stored sample step by step and the update lowers the loss', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

  await trainAndSave(page);
  await page.goto('/#/explain?sample=B-s1-f3');

  const title = page.getByTestId('step-title');
  await expect(title).toHaveText('Step 1 of 6: Input');
  await expect(page.getByRole('img', { name: /The input hand/ })).toBeVisible();
  await expect(page.getByRole('cell', { name: /20 pinky tip/ })).toBeVisible();
  await expect(page.getByLabel('True class')).toHaveValue('1');

  const next = page.getByRole('button', { name: 'Next' });
  await next.click();
  await expect(title).toHaveText('Step 2 of 6: Layer by layer');
  await expect(page.getByTestId('neuron-z')).toBeVisible();
  await next.click();
  await expect(title).toHaveText('Step 3 of 6: Softmax');
  await next.click();
  await expect(title).toHaveText('Step 4 of 6: Loss');
  const loss = parse(await page.getByTestId('loss-value').textContent());
  await next.click();
  await expect(title).toHaveText('Step 5 of 6: Backward');
  await expect(page.getByRole('img', { name: /gradients mode/ })).toBeVisible();
  await next.click();
  await expect(title).toHaveText('Step 6 of 6: Update');

  const before = parse(await page.getByTestId('loss-before').textContent());
  const after = parse(await page.getByTestId('loss-after').textContent());
  console.log(`[explain] loss ${loss} -> ${after}`);
  expect(Number.isFinite(loss) && loss > 0).toBe(true);
  expect(before).toBe(loss);
  expect(after).toBeLessThan(loss);
  expect(parse(await page.getByTestId('loss-change').textContent())).toBeLessThan(0);

  // Next stops at the last step but keeps focus; the arrow keys move back.
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await expect(next).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await expect(title).toHaveText('Step 5 of 6: Backward');

  // Without a sample in the hash, the picker opens any stored sample.
  await page.goto('/#/explain');
  await expect(page.getByText('Choose a sample to explain')).toBeVisible();
  await page.getByRole('combobox', { name: 'Class', exact: true }).selectOption({ label: 'C (100)' });
  await page.getByRole('button', { name: 'Explain this sample' }).click();
  await expect(title).toHaveText('Step 5 of 6: Backward');
  await expect(page.getByLabel('True class')).toHaveValue('2');

  expect(errors).toEqual([]);
});

test('shows where to train when there is no saved model', async ({ page }) => {
  await page.goto('/#/explain');
  await expect(page.getByText('Explain needs a trained model.')).toBeVisible();
  await expect(page.getByRole('link', { name: 'Train', exact: true }).last()).toBeVisible();
});
