import { describe, expect, it } from 'vitest';
import { histogram, symmetricRange } from './binning';

describe('histogram', () => {
  it('bins values over the data extent', () => {
    const h = histogram([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5);
    expect(Array.from(h.edges)).toEqual([0, 2, 4, 6, 8, 10]);
    expect(Array.from(h.counts)).toEqual([2, 2, 2, 2, 3]); // last bin includes 10
    expect(h.total).toBe(11);
    expect(h.mean).toBe(5);
    expect(h.std).toBeCloseTo(Math.sqrt(10), 10);
  });

  it('counts every finite value exactly once', () => {
    const values = Float32Array.from({ length: 1000 }, (_, i) => Math.sin(i) * 0.3);
    const h = histogram(values, 17);
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(1000);
  });

  it('skips non-finite values and clamps to the range', () => {
    const h = histogram([Number.NaN, -5, 0.1, 0.9, Number.POSITIVE_INFINITY, 5], 2, [0, 1]);
    expect(h.total).toBe(4);
    expect(Array.from(h.counts)).toEqual([2, 2]);
  });

  it('handles constant and empty input', () => {
    const c = histogram([2, 2, 2], 4);
    expect(c.edges[0]).toBe(1.5);
    expect(c.edges[4]).toBe(2.5);
    expect(c.counts.reduce((a, b) => a + b, 0)).toBe(3);
    const e = histogram([], 3);
    expect(e.total).toBe(0);
    expect(Array.from(e.counts)).toEqual([0, 0, 0]);
    expect(histogram([1], 0).counts.length).toBe(1);
  });
});

describe('symmetricRange', () => {
  it('centres on zero', () => {
    expect(symmetricRange([-0.2, 0.5, 0.1])).toEqual([-0.5, 0.5]);
    expect(symmetricRange([])).toEqual([-1, 1]);
  });
});
