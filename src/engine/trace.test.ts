import { describe, expect, it } from 'vitest';
import { softmaxCrossEntropy } from './losses';
import { Sequential, createDefaultModel } from './model';
import { Rng } from './rng';
import { zeros } from './tensor';
import { traceSample } from './trace';

function randomInput(n: number, seed: number): Float32Array {
  const rng = new Rng(seed);
  return Float32Array.from({ length: n }, () => rng.gaussian());
}

describe('traceSample', () => {
  const model = createDefaultModel(3, 5, 8);
  const x = randomInput(8, 1);
  const yTrue = 2;

  it('reports gradients equal to backward for batch size 1', () => {
    const trace = traceSample(model, x, yTrue);
    const X = zeros(1, 8);
    X.data.set(x);
    const probs = zeros(1, 5);
    const grad = zeros(1, 5);
    const loss = softmaxCrossEntropy(model.forward(X), [yTrue], probs, grad);
    model.backward(grad);
    expect(trace.loss).toBe(loss);
    model.layers.forEach((layer, i) => {
      const t = trace.layers[i];
      expect(Array.from(t?.dLdW ?? [])).toEqual(Array.from(layer.dW.data));
      expect(Array.from(t?.dLdb ?? [])).toEqual(Array.from(layer.db));
      expect(Array.from(t?.dLdz ?? [])).toEqual(Array.from(layer.dLdz?.data ?? []));
    });
  });

  it('exposes consistent forward values', () => {
    const trace = traceSample(model, x, yTrue);
    expect(trace.layers).toHaveLength(3);
    expect(Array.from(trace.layers[0]?.x ?? [])).toEqual(Array.from(x));
    for (let i = 1; i < trace.layers.length; i++) {
      expect(Array.from(trace.layers[i]?.x ?? [])).toEqual(Array.from(trace.layers[i - 1]?.a ?? []));
    }
    // z_j = Σ_i x_i W_ij + b_j for one neuron of the first layer.
    const l0 = trace.layers[0];
    if (!l0) throw new Error('missing layer');
    const j = 3;
    let z = l0.b[j] ?? 0;
    for (let i = 0; i < l0.inputs; i++) z += (l0.x[i] ?? 0) * (l0.W[i * l0.units + j] ?? 0);
    expect(l0.z[j]).toBeCloseTo(z, 4);
    expect(l0.a[j]).toBe(Math.max(0, l0.z[j] ?? 0));
    expect(Array.from(trace.logits)).toEqual(Array.from(trace.layers[2]?.a ?? []));
  });

  it('reports probabilities, loss and dL/dz = p − y at the output', () => {
    const trace = traceSample(model, x, yTrue);
    const p = model.predict(x);
    for (let c = 0; c < 5; c++) expect(trace.probabilities[c]).toBeCloseTo(p[c] ?? NaN, 6);
    expect(trace.loss).toBeCloseTo(-Math.log(trace.probabilities[yTrue] ?? NaN), 5);
    expect(trace.predicted).toBe(p.indexOf(Math.max(...p)));
    const out = trace.layers[2];
    for (let c = 0; c < 5; c++) {
      const expected = (trace.probabilities[c] ?? 0) - (c === yTrue ? 1 : 0);
      expect(out?.dLdz[c]).toBeCloseTo(expected, 6);
      expect(out?.dLda[c]).toBeCloseTo(expected, 6);
    }
  });

  it('does not modify weights and restores gradient buffers', () => {
    const before = model.getWeights();
    for (const p of model.params()) p.grad.fill(7);
    traceSample(model, x, yTrue);
    expect(Array.from(model.getWeights())).toEqual(Array.from(before));
    for (const p of model.params()) expect(p.grad.every((v) => v === 7)).toBe(true);
  });

  it('is deterministic even with dropout layers (inference mode)', () => {
    const drop = new Sequential(
      {
        inputs: 8,
        layers: [
          { units: 16, activation: 'relu', dropout: 0.5 },
          { units: 5, activation: 'linear' },
        ],
      },
      1,
    );
    const a = traceSample(drop, x, 1);
    const b = traceSample(drop, x, 1);
    expect(Array.from(a.layers[0]?.dLdW ?? [])).toEqual(Array.from(b.layers[0]?.dLdW ?? []));
    expect(a.loss).toBe(b.loss);
  });

  it('validates inputs', () => {
    expect(() => traceSample(model, x, 5)).toThrow();
    expect(() => traceSample(model, x, -1)).toThrow();
    expect(() => traceSample(model, x.subarray(0, 4), 0)).toThrow();
  });
});

describe('applyUpdatePreview', () => {
  const model = createDefaultModel(4, 5, 8);
  const x = randomInput(8, 2);
  const trace = traceSample(model, x, 1);

  it('applies W − lr·dL/dW to a copy and lowers the loss', () => {
    const before = model.getWeights();
    const lr = 0.05;
    const preview = trace.applyUpdatePreview(lr);
    expect(Array.from(model.getWeights())).toEqual(Array.from(before));
    expect(preview.loss).toBeLessThan(trace.loss);
    const l0 = trace.layers[0];
    const u0 = preview.layers[0];
    if (!l0 || !u0) throw new Error('missing layer');
    for (const j of [0, 10, 100]) {
      expect(u0.W[j]).toBeCloseTo((l0.W[j] ?? 0) - lr * (l0.dLdW[j] ?? 0), 6);
      expect(u0.deltaW[j]).toBeCloseTo(-lr * (l0.dLdW[j] ?? 0), 6);
    }
    expect(Array.from(preview.forward[0]?.x ?? [])).toEqual(Array.from(x));
    expect(preview.probabilities.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 5);
    expect(preview.predicted).toBeGreaterThanOrEqual(0);
  });

  it('runs the real forward pass of the updated weights', () => {
    const preview = trace.applyUpdatePreview(0.1);
    const copy = model.clone();
    copy.setWeights(Float32Array.from(preview.layers.flatMap((l) => [...l.W, ...l.b])));
    const p = copy.predict(x);
    for (let c = 0; c < 5; c++) expect(preview.probabilities[c]).toBeCloseTo(p[c] ?? NaN, 6);
  });

  it('with lr 0 reproduces the original loss', () => {
    expect(trace.applyUpdatePreview(0).loss).toBeCloseTo(trace.loss, 6);
  });
});
