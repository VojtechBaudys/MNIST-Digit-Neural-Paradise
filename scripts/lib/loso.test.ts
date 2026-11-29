import { describe, expect, it } from 'vitest';
import { deserializeModel } from '../../src/engine/index';
import { DEFAULT_NORMALIZE_CONFIG } from '../../src/features/normalize';
import {
  type PretrainOptions,
  losoFolds,
  meanStd,
  metricsMarkdown,
  runLoso,
  selectRows,
  trainFinalModel,
} from './loso';
import { syntheticClusters } from './synthetic';

const OPTS: PretrainOptions = { epochs: 30, lr: 0.01, batchSize: 32, seed: 3, l2: 1e-4 };

function clusters() {
  return syntheticClusters({ signers: ['s1', 's2', 's3'], classes: ['A', 'B', 'C', 'none'], perClass: 20 });
}

describe('losoFolds', () => {
  it('holds out exactly one signer per fold and never leaks it into training', () => {
    const ds = clusters();
    const folds = losoFolds(ds);
    expect(folds.map((f) => f.heldOut)).toEqual([0, 1, 2]);
    for (const f of folds) {
      expect(f.testRows.length).toBe(80);
      expect(f.trainRows.length).toBe(160);
      expect(f.testRows.every((r) => ds.signerIdx[r] === f.heldOut)).toBe(true);
      expect(f.trainRows.some((r) => ds.signerIdx[r] === f.heldOut)).toBe(false);
      expect(new Set([...f.trainRows, ...f.testRows]).size).toBe(240);
    }
  });

  it('skips signers without samples and needs two signers', () => {
    const ds = clusters();
    const onlyTwo = { ...ds, signers: [...ds.signers, 'empty'], signerIdx: ds.signerIdx.map((s) => s % 2) };
    expect(losoFolds(onlyTwo).map((f) => f.heldOut)).toEqual([0, 1]);
    expect(() => losoFolds({ ...ds, signerIdx: ds.signerIdx.map(() => 0) })).toThrow(/two signers/);
  });
});

describe('selectRows', () => {
  it('copies the chosen feature rows and labels', () => {
    const ds = clusters();
    const { X, y } = selectRows(ds, [5, 100]);
    expect(X.rows).toBe(2);
    expect(X.cols).toBe(63);
    expect(Array.from(X.data.subarray(63, 126))).toEqual(
      Array.from(ds.features.subarray(100 * 63, 101 * 63)),
    );
    expect(Array.from(y)).toEqual([ds.labels[5], ds.labels[100]]);
  });
});

describe('meanStd', () => {
  it('uses the sample standard deviation', () => {
    expect(meanStd([0.5, 0.7, 0.9])).toEqual({ mean: expect.closeTo(0.7, 10), std: expect.closeTo(0.2, 10) });
    expect(meanStd([0.8])).toEqual({ mean: 0.8, std: 0 });
  });
});

describe('runLoso', () => {
  it('reports accuracy per held-out signer and the mean', () => {
    const ds = clusters();
    const seen: string[] = [];
    const result = runLoso(ds, OPTS, (f) => seen.push(f.signer));
    expect(seen).toEqual(['s1', 's2', 's3']);
    expect(result.folds.map((f) => f.signer)).toEqual(['s1', 's2', 's3']);
    for (const f of result.folds) {
      expect(f.trainSigners).not.toContain(f.signer);
      expect(f.trainSigners).toHaveLength(2);
      expect(f.testSamples).toBe(80);
      expect(f.acc).toBeGreaterThan(0.9);
    }
    expect(result.mean).toBeCloseTo(result.folds.reduce((a, f) => a + f.acc, 0) / 3, 10);
    expect(result.std).toBeGreaterThanOrEqual(0);

    const md = metricsMarkdown(result, ds, OPTS);
    expect(md).toContain('| Held-out signer | Train samples | Test samples | Accuracy |');
    expect(md).toMatch(/\| s2 \| 160 \| 80 \| \d+\.\d %/);
    expect(md).toContain('**Mean ± std**');
  });

  it('is deterministic for a fixed seed', () => {
    const ds = clusters();
    const opts = { ...OPTS, epochs: 3 };
    expect(runLoso(ds, opts).folds.map((f) => f.acc)).toEqual(runLoso(ds, opts).folds.map((f) => f.acc));
  });
});

describe('trainFinalModel', () => {
  it('writes the engine format with classes and the normalize config', () => {
    const ds = clusters();
    const json = trainFinalModel(ds, OPTS);
    expect(json.classes).toEqual(['A', 'B', 'C', 'none']);
    expect(json.normalizeCfg).toEqual({ ...DEFAULT_NORMALIZE_CONFIG });
    expect(json.arch.layers.map((l) => l.units)).toEqual([64, 32, 4]);
    const { model } = deserializeModel(JSON.parse(JSON.stringify(json)));
    const probs = model.predict(ds.features.subarray(0, 63));
    expect(probs.indexOf(Math.max(...probs))).toBe(ds.labels[0]);
  });
});
