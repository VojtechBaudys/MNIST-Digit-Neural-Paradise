import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { decodeDataset, encodeDataset } from '../src/data/datasetFile';
import type { Dataset } from '../src/data/types';

function fixture(): Dataset {
  const classes = [
    { id: 'A', label: 'A', builtin: true },
    { id: 'B', label: 'B', builtin: true },
    { id: 'custom:wave', label: 'Wave', builtin: false },
  ];
  const sessions = [
    { id: 's-a', classId: 'A', createdAt: 1_700_000_000_000 },
    { id: 's-b', classId: 'B', createdAt: 1_700_000_001_000 },
    { id: 's-w', classId: 'custom:wave', createdAt: 1_700_000_002_000 },
  ];
  const samples = Array.from({ length: 7 }, (_, i) => {
    const session = sessions[i % 3]!;
    return {
      id: `sample-${i}`,
      classId: session.classId,
      sessionId: session.id,
      handedness: i % 2 ? ('Left' as const) : ('Right' as const),
      createdAt: session.createdAt + i,
      features: Float32Array.from({ length: 63 }, (_, k) => Math.sin(i * 63 + k) * 1.37),
    };
  });
  return { classes, sessions, samples };
}

const byId = <T extends { id: string }>(xs: T[]) => [...xs].sort((a, b) => a.id.localeCompare(b.id));

test('a dataset survives a reload and export → import round-trips exactly', async ({ page }) => {
  const original = fixture();
  await page.goto('/#/collect');
  await expect(page.getByRole('heading', { level: 1, name: 'Collect' })).toBeVisible();

  await page.getByRole('radio', { name: /Replace my samples/ }).check();
  await page
    .getByTestId('import-dataset')
    .locator('input[type=file]')
    .setInputFiles({
      name: 'fixture.json',
      mimeType: 'application/json',
      buffer: Buffer.from(encodeDataset(original)),
    });
  await expect(page.getByText('Imported fixture.json.')).toBeVisible();
  await expect(page.getByRole('radio', { name: /^A\s*3$/ })).toBeVisible();

  await page.reload();
  await expect(page.getByRole('radio', { name: /^A\s*3$/ })).toBeVisible();
  await expect(page.getByRole('radio', { name: /^Wave\s*2$/ })).toBeVisible();

  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export dataset' }).click(),
  ]);
  const exported = decodeDataset(await readFile((await download.path())!, 'utf8'));

  // Same sessions and samples, bit-exact features. The preset classes are added on first run.
  expect(byId(exported.sessions)).toEqual(byId(original.sessions));
  const a = byId(exported.samples);
  const b = byId(original.samples);
  expect(a.map(({ features: _f, ...rest }) => rest)).toEqual(b.map(({ features: _f, ...rest }) => rest));
  a.forEach((s, i) => expect(Buffer.from(s.features.buffer)).toEqual(Buffer.from(b[i]!.features.buffer)));
  for (const c of original.classes) expect(exported.classes).toContainEqual(c);
});
