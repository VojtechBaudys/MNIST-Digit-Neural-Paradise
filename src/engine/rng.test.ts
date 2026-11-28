import { describe, expect, it } from 'vitest';
import { Rng, deriveSeed, mulberry32, shuffleInPlace } from './rng';

describe('mulberry32', () => {
  it('is deterministic for a given seed', () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    for (let i = 0; i < 100; i++) expect(a()).toBe(b());
  });

  it('gives different streams for different seeds', () => {
    const a = mulberry32(1);
    const b = mulberry32(2);
    const same = Array.from({ length: 20 }, () => a() === b()).filter(Boolean).length;
    expect(same).toBeLessThan(2);
  });

  it('stays in [0, 1) and is roughly uniform', () => {
    const next = mulberry32(7);
    const bins = new Array<number>(10).fill(0);
    const n = 20000;
    for (let i = 0; i < n; i++) {
      const v = next();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
      const bin = Math.floor(v * 10);
      bins[bin] = (bins[bin] ?? 0) + 1;
    }
    for (const count of bins) expect(Math.abs(count - n / 10)).toBeLessThan(n / 10 / 10);
  });
});

describe('Rng', () => {
  it('can save and restore its state', () => {
    const rng = new Rng(3);
    rng.next();
    const saved = rng.getState();
    const first = [rng.next(), rng.next(), rng.gaussian()];
    rng.setState(saved);
    expect([rng.next(), rng.next(), rng.gaussian()]).toEqual(first);
  });

  it('draws integers in range', () => {
    const rng = new Rng(5);
    const seen = new Set<number>();
    for (let i = 0; i < 1000; i++) {
      const v = rng.nextInt(6);
      expect(Number.isInteger(v)).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(6);
      seen.add(v);
    }
    expect(seen.size).toBe(6);
  });

  it('draws gaussians with the requested mean and standard deviation', () => {
    const rng = new Rng(11);
    const n = 20000;
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const v = rng.gaussian(2, 3);
      expect(Number.isFinite(v)).toBe(true);
      sum += v;
      sumSq += v * v;
    }
    const mean = sum / n;
    const std = Math.sqrt(sumSq / n - mean * mean);
    expect(mean).toBeCloseTo(2, 1);
    expect(std).toBeGreaterThan(2.9);
    expect(std).toBeLessThan(3.1);
  });
});

describe('shuffleInPlace', () => {
  it('produces a permutation, deterministically for a seed', () => {
    const a = Int32Array.from({ length: 50 }, (_, i) => i);
    const b = Int32Array.from({ length: 50 }, (_, i) => i);
    shuffleInPlace(a, new Rng(9));
    shuffleInPlace(b, new Rng(9));
    expect(Array.from(a)).toEqual(Array.from(b));
    expect(Array.from(a).sort((x, y) => x - y)).toEqual(Array.from({ length: 50 }, (_, i) => i));
    expect(Array.from(a)).not.toEqual(Array.from({ length: 50 }, (_, i) => i));
  });

  it('works on plain arrays', () => {
    const arr = ['a', 'b', 'c', 'd'];
    shuffleInPlace(arr, new Rng(1));
    expect([...arr].sort()).toEqual(['a', 'b', 'c', 'd']);
  });
});

describe('deriveSeed', () => {
  it('gives distinct, stable 32-bit seeds per stream', () => {
    expect(deriveSeed(1, 0)).toBe(deriveSeed(1, 0));
    expect(deriveSeed(1, 0)).not.toBe(deriveSeed(1, 1));
    expect(deriveSeed(1, 0)).not.toBe(deriveSeed(2, 0));
    expect(deriveSeed(1, 0) >>> 0).toBe(deriveSeed(1, 0));
  });
});
