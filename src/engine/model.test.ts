import { describe, expect, it } from 'vitest';
import { numericGradient, relativeError } from './gradcheck';
import { softmaxCrossEntropy } from './losses';
import { DEFAULT_ARCH, Sequential, createDefaultModel, defaultArch, forEachChunk } from './model';
import { Rng } from './rng';
import { type Mat, zeros } from './tensor';

function randomMat(rng: Rng, rows: number, cols: number): Mat {
  const m = zeros(rows, cols);
  for (let i = 0; i < m.data.length; i++) m.data[i] = rng.gaussian();
  return m;
}

describe('Sequential', () => {
  it('builds the default 63 → 64 → 32 → 24 architecture', () => {
    const model = createDefaultModel(1);
    expect(model.layers.map((l) => [l.inputs, l.units, l.activation.name])).toEqual([
      [63, 64, 'relu'],
      [64, 32, 'relu'],
      [32, 24, 'linear'],
    ]);
    expect(model.paramCount).toBe(63 * 64 + 64 + 64 * 32 + 32 + 32 * 24 + 24);
    expect(DEFAULT_ARCH).toEqual(defaultArch());
    expect(model.params().map((p) => p.name)).toEqual([
      'dense0.W',
      'dense0.b',
      'dense1.W',
      'dense1.b',
      'dense2.W',
      'dense2.b',
    ]);
    expect(model.params().map((p) => p.decay)).toEqual([true, false, true, false, true, false]);
  });

  it('initialises identically for the same seed and differently otherwise', () => {
    const a = createDefaultModel(7).getWeights();
    const b = createDefaultModel(7).getWeights();
    const c = createDefaultModel(8).getWeights();
    expect(Array.from(a)).toEqual(Array.from(b));
    expect(Array.from(a)).not.toEqual(Array.from(c));
  });

  it('end-to-end gradients match finite differences', () => {
    const arch = {
      inputs: 3,
      layers: [
        { units: 5, activation: 'tanh' as const },
        { units: 4, activation: 'sigmoid' as const },
        { units: 3, activation: 'linear' as const },
      ],
    };
    const model = new Sequential(arch, 5);
    const rng = new Rng(2);
    const X = randomMat(rng, 4, 3);
    const y = [0, 2, 1, 2];
    const probs = zeros(4, 3);
    const grad = zeros(4, 3);
    const loss = (): number => softmaxCrossEntropy(model.forward(X), y, probs);
    softmaxCrossEntropy(model.forward(X), y, probs, grad);
    model.backward(grad);
    for (const p of model.params()) {
      const analytic = Float32Array.from(p.grad);
      const numeric = numericGradient(loss, p.value, 1e-2);
      expect(relativeError(analytic, numeric), p.name).toBeLessThan(1e-2);
    }
  });

  it('predicts probabilities consistently for single samples and batches', () => {
    const model = createDefaultModel(3, 4, 6);
    const rng = new Rng(4);
    const X = randomMat(rng, 300, 6); // more than one evaluation chunk
    const proba = model.predictProba(X);
    const classes = model.predictClasses(X);
    for (const r of [0, 150, 299]) {
      const p = model.predict(X.data.subarray(r * 6, (r + 1) * 6));
      expect(p.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 5);
      for (let c = 0; c < 4; c++) expect(p[c]).toBeCloseTo(proba.data[r * 4 + c] ?? NaN, 6);
      expect(classes[r]).toBe(p.indexOf(Math.max(...p)));
    }
    expect(() => model.predict([1, 2])).toThrow();
  });

  it('round-trips weights and clones independently', () => {
    const model = createDefaultModel(9);
    model.freezeLayer(0);
    const copy = model.clone();
    expect(Array.from(copy.getWeights())).toEqual(Array.from(model.getWeights()));
    expect(copy.layers[0]?.frozen).toBe(true);
    copy.layers[1]?.W.data.fill(0);
    expect(model.layers[1]?.W.data.some((v) => v !== 0)).toBe(true);
    expect(() => model.setWeights(new Float32Array(3))).toThrow();
    const w = model.getWeights();
    w[0] = 42;
    model.setWeights(w);
    expect(model.layers[0]?.W.data[0]).toBe(42);
  });

  it('exposes frozen state through params', () => {
    const model = createDefaultModel(1);
    expect(model.params()[0]?.frozen).toBe(false);
    model.freezeLayer(0);
    expect(model.params()[0]?.frozen).toBe(true);
    expect(model.params()[2]?.frozen).toBe(false);
    model.freezeLayer(0, false);
    expect(model.params()[0]?.frozen).toBe(false);
    expect(() => model.freezeLayer(5)).toThrow();
  });

  it('rejects an empty architecture', () => {
    expect(() => new Sequential({ inputs: 2, layers: [] })).toThrow();
  });
});

describe('forEachChunk', () => {
  it('visits every row once in order', () => {
    const X = zeros(5, 2);
    X.data.forEach((_, i) => (X.data[i] = i));
    const seen: number[] = [];
    forEachChunk(X, 2, (view, start) => {
      expect(view.data[0]).toBe(start * 2);
      seen.push(view.rows);
    });
    expect(seen).toEqual([2, 2, 1]);
  });
});
