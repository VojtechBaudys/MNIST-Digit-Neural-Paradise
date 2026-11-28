import { describe, expect, it } from 'vitest';
import { numericGradient, relativeError } from './gradcheck';
import { softmaxCrossEntropy, softmaxRows } from './losses';
import { Rng } from './rng';
import { fromRows, zeros } from './tensor';

describe('softmaxRows', () => {
  it('produces rows that sum to one', () => {
    const z = fromRows([
      [1, 2, 3],
      [0, 0, 0],
    ]);
    const p = softmaxRows(z, zeros(2, 3));
    for (let r = 0; r < 2; r++) {
      const s = (p.data[r * 3] ?? 0) + (p.data[r * 3 + 1] ?? 0) + (p.data[r * 3 + 2] ?? 0);
      expect(s).toBeCloseTo(1, 6);
    }
    expect(p.data[3]).toBeCloseTo(1 / 3, 6);
  });

  it('is stable for logits of ±1000', () => {
    const z = fromRows([
      [1000, -1000, 999],
      [-1000, -1000, -1000],
    ]);
    const p = softmaxRows(z, zeros(2, 3));
    for (const v of p.data) expect(Number.isFinite(v)).toBe(true);
    expect(p.data[0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 5);
    expect(p.data[1]).toBe(0);
    expect(p.data[3]).toBeCloseTo(1 / 3, 6);
  });
});

describe('softmaxCrossEntropy', () => {
  it('returns the mean of −log p(true) and dL/dz = (p − y) / batch', () => {
    const z = fromRows([
      [2, 1, 0],
      [0, 0, 0],
    ]);
    const probs = zeros(2, 3);
    const grad = zeros(2, 3);
    const loss = softmaxCrossEntropy(z, [0, 2], probs, grad);
    const p0 = Math.exp(2) / (Math.exp(2) + Math.exp(1) + 1);
    expect(loss).toBeCloseTo((-Math.log(p0) - Math.log(1 / 3)) / 2, 5);
    expect(grad.data[0]).toBeCloseTo((p0 - 1) / 2, 6);
    expect(grad.data[5]).toBeCloseTo((1 / 3 - 1) / 2, 6);
    expect(grad.data[4]).toBeCloseTo(1 / 3 / 2, 6);
  });

  it('is finite for logits of ±1000', () => {
    const z = fromRows([
      [1000, -1000, 0],
      [-1000, 1000, 0],
    ]);
    const probs = zeros(2, 3);
    const grad = zeros(2, 3);
    const loss = softmaxCrossEntropy(z, [0, 0], probs, grad);
    expect(Number.isFinite(loss)).toBe(true);
    // Row 0 is confidently right (loss ≈ 0), row 1 confidently wrong (loss ≈ 2000).
    expect(loss).toBeCloseTo(1000, 3);
    for (const v of grad.data) expect(Number.isFinite(v)).toBe(true);
  });

  it('matches finite differences', () => {
    const rng = new Rng(3);
    const rows = 4;
    const cols = 5;
    const z = zeros(rows, cols);
    for (let i = 0; i < z.data.length; i++) z.data[i] = rng.gaussian(0, 2);
    const labels = [0, 3, 4, 1];
    const probs = zeros(rows, cols);
    const grad = zeros(rows, cols);
    softmaxCrossEntropy(z, labels, probs, grad);
    const numeric = numericGradient(() => softmaxCrossEntropy(z, labels, probs), z.data, 1e-2);
    expect(relativeError(grad.data, numeric)).toBeLessThan(1e-2);
  });

  it('can skip the gradient and validates its inputs', () => {
    const z = fromRows([[1, 2]]);
    const probs = zeros(1, 2);
    expect(softmaxCrossEntropy(z, [1], probs, null)).toBeGreaterThan(0);
    expect(() => softmaxCrossEntropy(z, [2], probs)).toThrow();
    expect(() => softmaxCrossEntropy(z, [], probs)).toThrow();
    expect(() => softmaxCrossEntropy(z, [0], z)).toThrow();
    expect(() => softmaxCrossEntropy(z, [0], zeros(1, 3))).toThrow();
  });
});
