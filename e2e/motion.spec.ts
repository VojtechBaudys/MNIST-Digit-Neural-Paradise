import { expect, test } from '@playwright/test';

test('reduced motion turns off transitions and the focus ring stays visible', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/#/practice');
  const button = page.getByRole('button', { name: 'Start camera' });
  const duration = await button.evaluate((el) => getComputedStyle(el).transitionDuration);
  expect(duration.split(',').every((d) => Number.parseFloat(d) === 0)).toBe(true);

  // Keyboard focus shows a 2px outline (DESIGN.md accessibility).
  await page.keyboard.press('Tab');
  await page.keyboard.press('Tab');
  const outline = await page.evaluate(() => {
    const el = document.activeElement;
    return el ? getComputedStyle(el).outlineWidth : '';
  });
  expect(outline).toBe('2px');
});
