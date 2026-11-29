import { expect, test } from '@playwright/test';
import { datasetFile, syntheticDataset } from './fixtures';

test('trains in a worker to >90 % validation accuracy without blocking the UI', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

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
  await page.getByLabel('Epochs').fill('300');
  await page.getByLabel('Learning rate').fill('0.01');

  // Measure main-thread frame gaps while the worker trains.
  await page.evaluate(() => {
    const w = window as unknown as { __gaps: number[]; __stop: boolean };
    w.__gaps = [];
    w.__stop = false;
    let last = performance.now();
    const loop = (t: number) => {
      w.__gaps.push(t - last);
      last = t;
      if (!w.__stop) requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  });

  await page.getByRole('button', { name: 'Start', exact: true }).click();
  await expect(page.getByText(/^done$/)).toBeVisible({ timeout: 60_000 });

  const gaps = await page.evaluate(() => {
    const w = window as unknown as { __gaps: number[]; __stop: boolean };
    w.__stop = true;
    return w.__gaps.slice(2).sort((a, b) => a - b);
  });
  const p95 = gaps[Math.floor(gaps.length * 0.95)] ?? 0;
  console.log(
    `[frames] ${gaps.length} frames, p95 gap ${p95.toFixed(1)} ms, max ${gaps.at(-1)?.toFixed(1)} ms`,
  );
  test.info().annotations.push({ type: 'frames', description: `p95 ${p95.toFixed(1)} ms` });
  // Headless CI machines are noisy; this guards against the worker blocking the UI thread outright.
  expect(p95).toBeLessThan(50);

  const valAcc = await page
    .getByText(/^Val accuracy$/)
    .locator('xpath=following-sibling::span')
    .textContent();
  const pct = Number.parseFloat(valAcc ?? '0');
  console.log(`[train] val accuracy ${valAcc}`);
  expect(pct).toBeGreaterThan(90);

  // Save the model and see it listed as in use.
  await page.getByRole('button', { name: 'Save model' }).click();
  await expect(page.getByText(/\(in use\)/)).toBeVisible();
  expect(errors).toEqual([]);
});
