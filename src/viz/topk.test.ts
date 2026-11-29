import { describe, expect, it } from 'vitest';
import { allocateQuota, bucketize, topKIndices, TopKSelector, widthLevel } from './topk';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function reference(values: ArrayLike<number>, k: number): number[] {
  return Array.from(values, (v, i) => ({ v: Math.abs(Number.isNaN(v) ? 0 : v), i }))
    .sort((a, b) => b.v - a.v)
    .slice(0, k)
    .map((e) => e.v)
    .sort((a, b) => b - a);
}

describe('TopKSelector', () => {
  it('matches a full sort on random data', () => {
    const next = rng(7);
    const sel = new TopKSelector();
    for (const n of [1, 2, 10, 257, 4160]) {
      const values = Float32Array.from({ length: n }, () => next() * 2 - 1);
      for (const k of [0, 1, 5, Math.floor(n / 2), n - 1, n, n + 10]) {
        const got = Array.from(sel.select(values, k), (i) => Math.abs(values[i] ?? 0)).sort((a, b) => b - a);
        expect(got).toEqual(reference(values, k));
        expect(new Set(sel.select(values, k)).size).toBe(Math.max(0, Math.min(n, k)));
      }
    }
  });

  it('handles ties, zeros and NaN', () => {
    const values = new Float32Array(1000); // all zeros: must not degrade or loop
    values[10] = -3;
    values[500] = Number.NaN;
    values[999] = 3;
    const sel = new TopKSelector();
    expect(Array.from(sel.select(values, 2)).sort((a, b) => a - b)).toEqual([10, 999]);
    expect(sel.select(values, 5).length).toBe(5);
    expect(sel.select([], 3).length).toBe(0);
  });

  it('respects a count smaller than the array', () => {
    const sel = new TopKSelector();
    expect(Array.from(sel.select([1, 2, 9, 8], 1, 2))).toEqual([1]);
  });

  it('returns sorted indices from the convenience wrapper', () => {
    expect(topKIndices([0.1, -0.9, 0.5, 0.2], 3)).toEqual([1, 2, 3]);
  });
});

describe('allocateQuota', () => {
  it('splits proportionally and sums to the budget', () => {
    const q = allocateQuota([1344, 2048, 768], 300);
    expect(q.reduce((a, b) => a + b, 0)).toBe(300);
    expect(q).toEqual([97, 148, 55]);
  });

  it('caps at the total and per layer', () => {
    expect(allocateQuota([3, 5], 100)).toEqual([3, 5]);
    expect(allocateQuota([0, 0], 10)).toEqual([0, 0]);
    expect(allocateQuota([1, 1, 1], 2).reduce((a, b) => a + b, 0)).toBe(2);
  });
});

describe('bucketize', () => {
  it('groups items by key in input order', () => {
    const order = new Uint32Array(5);
    const offsets = new Uint32Array(4);
    bucketize([10, 11, 12, 13, 14], [2, 0, 2, 1, 0], 5, 3, order, offsets);
    expect(Array.from(offsets)).toEqual([0, 2, 3, 5]);
    expect(Array.from(order)).toEqual([11, 14, 13, 10, 12]);
  });
});

describe('widthLevel', () => {
  it('quantizes relative magnitude', () => {
    expect(widthLevel(0, 1, 6)).toBe(0);
    expect(widthLevel(-0.5, 1, 6)).toBe(3);
    expect(widthLevel(1, 1, 6)).toBe(5);
    expect(widthLevel(2, 0, 6)).toBe(0);
  });
});

describe('selection timing', () => {
  it('selects top-k from ~7k edges well inside the frame budget', () => {
    const next = rng(1);
    const values = Float32Array.from({ length: 4032 + 2048 + 768 }, () => (next() - 0.5) * 0.4);
    const sel = new TopKSelector();
    for (let i = 0; i < 20; i++) sel.select(values, 300); // warm up
    const runs = 200;
    const t0 = performance.now();
    for (let i = 0; i < runs; i++) sel.select(values, 300);
    const perCall = (performance.now() - t0) / runs;
    // The budget for a whole frame is 4 ms; selection should take a small fraction.
    expect(perCall).toBeLessThan(1);
  });
});
