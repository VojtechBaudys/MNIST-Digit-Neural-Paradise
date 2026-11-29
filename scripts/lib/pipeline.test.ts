/**
 * End to end on synthetic data: extraction-style JSONL in a temp folder → binary dataset →
 * LOSO + final model → model file that the app's deserializer accepts. Nothing is written
 * outside the temp folder (in particular not into public/data).
 */
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { deserializeModel } from '../../src/engine/index';
import { DEFAULT_NORMALIZE_CONFIG, normalize } from '../../src/features/normalize';
import { ISL_CLASSES } from './dataset-bin';
import { buildDatasetFile, readDatasetFile } from './dataset-file';
import { metricsMarkdown, runLoso, trainFinalModel } from './loso';
import { syntheticRecords } from './synthetic';

describe('pretraining pipeline (synthetic)', () => {
  let dir = '';
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), 'handnet-pretrain-'));
  });
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  it('builds the dataset, evaluates leave-one-signer-out and writes a loadable model', async () => {
    const records = syntheticRecords({
      signers: ['p1', 'p2', 'p3'],
      labels: ['A', 'B', 'L', 'none', 'Z'],
      framesPerLabel: 20,
      seed: 5,
    });
    const jsonl = records
      .map((r) =>
        JSON.stringify({
          ...r,
          world: r.world.map((p) => [p.x, p.y, p.z]),
          image: r.image.map((p) => [p.x, p.y, p.z]),
        }),
      )
      .join('\n');
    const jsonlPath = join(dir, 'landmarks.jsonl');
    const binPath = join(dir, 'out', 'isl.hnds');
    await writeFile(jsonlPath, `${jsonl}\n{"broken":\n`);

    const built = await buildDatasetFile(jsonlPath, binPath, { dedupeThreshold: 0.01 });
    expect(built.malformed).toHaveLength(1);
    expect(built.stats.unknownLabel).toBe(60); // Z moves, so it is not a class
    expect(built.stats.kept).toBe(240);

    const ds = await readDatasetFile(binPath);
    expect(ds.signers).toEqual(['p1', 'p2', 'p3']);
    expect(ds.classes).toEqual([...ISL_CLASSES]);
    expect(ds.normalizeCfg).toEqual({ ...DEFAULT_NORMALIZE_CONFIG });

    const opts = { epochs: 40, lr: 0.01, batchSize: 32, seed: 2, l2: 1e-4 };
    const loso = runLoso(ds, opts);
    expect(loso.folds.map((f) => f.signer)).toEqual(['p1', 'p2', 'p3']);
    for (const f of loso.folds) expect(f.acc).toBeGreaterThan(0.8);
    expect(metricsMarkdown(loso, ds, opts)).toContain('| p3 | 160 | 80 |');

    const modelPath = join(dir, 'isl-base.json');
    await writeFile(modelPath, JSON.stringify(trainFinalModel(ds, opts)));
    const loaded = deserializeModel(await readFile(modelPath, 'utf8'));
    expect(loaded.classes).toEqual([...ISL_CLASSES]);
    expect(loaded.normalizeCfg).toEqual({ ...DEFAULT_NORMALIZE_CONFIG });

    // A fresh frame of signer p2 signing "L", normalized the way the app does it.
    const fresh = syntheticRecords({
      signers: ['p1', 'p2', 'p3'],
      labels: ['A', 'B', 'L', 'none', 'Z'],
      framesPerLabel: 21,
      seed: 5,
    }).filter((r) => r.signer === 'p2' && r.label === 'L');
    const frame = fresh[fresh.length - 1];
    if (!frame) throw new Error('no frame');
    const probs = loaded.model.predict(normalize(frame.world, frame.handedness));
    expect(loaded.classes[probs.indexOf(Math.max(...probs))]).toBe('L');
  });
});
