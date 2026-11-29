import { describe, expect, it } from 'vitest';
import {
  accuracy,
  argmaxRows,
  confusionMatrix,
  gradientNorms,
  histogram,
  l2Norm,
  perClassMetrics,
  weightHistograms,
} from './metrics';
import { createDefaultModel } from './model';
import { fromRows } from './tensor';

describe('accuracy and argmax', () => {
  it('computes accuracy', () => {
    expect(accuracy([0, 1, 2, 2], [0, 1, 1, 2])).toBe(0.75);
    expect(Number.isNaN(accuracy([], []))).toBe(true);
    expect(() => accuracy([1], [])).toThrow();
  });

  it('takes the argmax of every row', () => {
    const m = fromRows([
      [0.1, 0.7, 0.2],
      [0.5, 0.2, 0.3],
    ]);
    expect(Array.from(argmaxRows(m))).toEqual([1, 0]);
  });
});

describe('confusion matrix and per-class metrics', () => {
  const truth = [0, 0, 1, 1, 1, 2];
  const pred = [0, 1, 1, 1, 0, 1];
  const cm = confusionMatrix(truth, pred, 3);

  it('counts true × predicted', () => {
    expect(Array.from(cm.counts)).toEqual([1, 1, 0, 1, 2, 0, 0, 1, 0]);
    expect(() => confusionMatrix([3], [0], 3)).toThrow();
    expect(() => confusionMatrix([0], [], 3)).toThrow();
  });

  it('derives precision, recall and support', () => {
    const m = perClassMetrics(cm);
    expect(Array.from(m.support)).toEqual([2, 3, 1]);
    expect(m.precision[0]).toBeCloseTo(1 / 2, 6);
    expect(m.precision[1]).toBeCloseTo(2 / 4, 6);
    expect(m.precision[2]).toBe(0); // never predicted
    expect(m.recall[0]).toBeCloseTo(1 / 2, 6);
    expect(m.recall[1]).toBeCloseTo(2 / 3, 6);
    expect(m.recall[2]).toBe(0);
  });
});

describe('histogram', () => {
  it('bins values over their range', () => {
    const h = histogram([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5);
    expect(h.min).toBe(0);
    expect(h.max).toBe(10);
    expect(Array.from(h.counts)).toEqual([2, 2, 2, 2, 3]);
  });

  it('clamps into a fixed range and ignores non-finite values', () => {
    const h = histogram([-5, 0.1, 0.6, 5, NaN, Infinity], 2, [0, 1]);
    expect(Array.from(h.counts)).toEqual([2, 2]);
  });

  it('handles constant and empty input', () => {
    expect(Array.from(histogram([3, 3, 3], 4).counts)).toEqual([3, 0, 0, 0]);
    expect(histogram([], 3)).toEqual({ min: 0, max: 0, counts: new Uint32Array(3) });
    expect(() => histogram([1], 0)).toThrow();
  });

  it('gives one weight histogram per layer', () => {
    const model = createDefaultModel(1);
    const hs = weightHistograms(model, 10);
    expect(hs).toHaveLength(3);
    expect(hs[0]?.counts.reduce((s, v) => s + v, 0)).toBe(63 * 64);
  });
});

describe('norms', () => {
  it('computes the L2 norm', () => {
    expect(l2Norm([3, 4])).toBe(5);
    expect(l2Norm([])).toBe(0);
  });

  it('computes the per-layer gradient norm over dW and db', () => {
    const model = createDefaultModel(1);
    model.layers[0]?.dW.data.fill(0);
    model.layers[0]?.db.fill(0);
    model.layers[1]?.dW.data.fill(0);
    model.layers[1]?.db.fill(0);
    model.layers[2]?.dW.data.fill(0);
    model.layers[2]?.db.fill(0);
    model.layers[1]?.dW.data.set([3]);
    model.layers[1]?.db.set([4]);
    expect(gradientNorms(model)).toEqual([0, 5, 0]);
  });
});
