import { expect, test, type Page } from '@playwright/test';

/** Collect console errors and uncaught exceptions for the whole test. */
function trackErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const url = msg.location().url;
    // Headed browsers request a favicon the app does not ship yet; that 404 is not an app error.
    if (url.endsWith('/favicon.ico')) return;
    errors.push(url ? `${msg.text()} (${url})` : msg.text());
  });
  page.on('pageerror', (err) => errors.push(err.message));
  return errors;
}

test('the shell renders and the navigation works', async ({ page }) => {
  const errors = trackErrors(page);
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: 'Practice' })).toBeVisible();

  const nav = page.getByRole('navigation', { name: 'Main' });
  for (const name of ['Collect', 'Train', 'Explain', 'Practice']) {
    await nav.getByRole('link', { name }).click();
    await expect(page.getByRole('heading', { level: 1, name })).toBeVisible();
    await expect(nav.getByRole('link', { name })).toHaveAttribute('aria-current', 'page');
  }
  expect(errors).toEqual([]);
});

test('the camera starts only on request and reaches the live state', async ({ page }) => {
  const errors = trackErrors(page);
  await page.goto('/#/practice');

  // Nothing is requested on page load.
  await expect(page.getByText('Your camera stays on this device.')).toBeVisible();
  const video = page.getByLabel('Camera view, mirrored');
  expect(await video.evaluate((v: HTMLVideoElement) => v.srcObject)).toBeNull();

  await page.getByRole('button', { name: 'Start camera' }).click();
  await expect(page.getByRole('button', { name: 'Stop camera' })).toBeVisible();

  // The fake camera is playing.
  await expect
    .poll(() => video.evaluate((v: HTMLVideoElement) => !v.paused && v.readyState >= 2 && v.videoWidth > 0))
    .toBe(true);

  // The detection loop runs. The fake camera shows no hand.
  await expect(page.getByTestId('hand-status')).toHaveText('No hand in view.', { timeout: 30_000 });
  await expect(page.getByTestId('readout-detect')).toHaveText(/^\d+\.\d ms$/);

  // Let the rolling averages settle, then record them.
  await page.waitForTimeout(5_000);
  const detect = await page.getByTestId('readout-detect').textContent();
  const fps = await page.getByTestId('readout-fps').textContent();
  const delegate = await page.getByTestId('readout-delegate').textContent();
  test.info().annotations.push({ type: 'timing', description: `detect ${detect}, ${fps}, ${delegate}` });
  console.log(`[timing] detect ${detect}, ${fps}, delegate ${delegate}`);

  await page.getByRole('button', { name: 'Stop camera' }).click();
  await expect(page.getByRole('button', { name: 'Start camera' })).toBeVisible();
  expect(await video.evaluate((v: HTMLVideoElement) => v.srcObject)).toBeNull();

  expect(errors).toEqual([]);
});
