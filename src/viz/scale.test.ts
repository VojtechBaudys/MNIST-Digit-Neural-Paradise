import { describe, expect, it } from 'vitest';
import { formatTick, linearScale, logTicks, niceNumber, niceTicks } from './scale';

describe('niceNumber', () => {
  it('picks 1, 2, 5 or 10 times a power of ten', () => {
    expect(niceNumber(0.43, true)).toBe(0.5);
    expect(niceNumber(2.4, true)).toBe(2);
    expect(niceNumber(8, true)).toBe(10);
    expect(niceNumber(3.1, false)).toBe(5);
    expect(niceNumber(0, true)).toBe(1);
  });
});

describe('niceTicks', () => {
  it('covers the domain with round ticks', () => {
    const t = niceTicks(0, 1, 5);
    expect(t.ticks).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(t.decimals).toBe(1);
  });

  it('extends to round bounds', () => {
    const t = niceTicks(0.13, 2.71, 5);
    expect(t.min).toBeLessThanOrEqual(0.13);
    expect(t.max).toBeGreaterThanOrEqual(2.71);
    expect(t.ticks).toEqual([0, 1, 2, 3]);
  });

  it('has no floating point noise', () => {
    const t = niceTicks(0.1, 0.7, 7);
    for (const v of t.ticks) expect(String(v).length).toBeLessThanOrEqual(4);
  });

  it('handles negative, reversed, empty and non-finite domains', () => {
    expect(niceTicks(-3, 3, 4).ticks).toEqual([-5, 0, 5]);
    expect(niceTicks(10, 0, 3).ticks).toEqual([0, 5, 10]);
    const flat = niceTicks(5, 5, 5);
    expect(flat.min).toBeLessThan(5);
    expect(flat.max).toBeGreaterThan(5);
    expect(niceTicks(0, 0).ticks.length).toBeGreaterThan(1);
    expect(niceTicks(Number.NaN, Number.POSITIVE_INFINITY).ticks.length).toBeGreaterThan(1);
    expect(Object.is(niceTicks(-1, 1, 3).ticks[1], 0)).toBe(true);
  });

  it('works for large ranges', () => {
    expect(niceTicks(0, 9500, 5).ticks).toEqual([0, 2000, 4000, 6000, 8000, 10000]);
  });
});

describe('logTicks', () => {
  it('returns powers of ten', () => {
    expect(logTicks(0.004, 2).ticks).toEqual([0.001, 0.01, 0.1, 1, 10]);
    expect(logTicks(1, 1).ticks).toEqual([1, 10]);
  });
});

describe('formatTick', () => {
  it('uses the step decimals', () => {
    expect(formatTick(0.2, 1)).toBe('0.2');
    expect(formatTick(2, 0)).toBe('2');
    expect(formatTick(0, 3)).toBe('0.000');
    expect(formatTick(0.0001, 4)).toBe('1e-4');
    expect(formatTick(200000, 0)).toBe('2e5');
  });
});

describe('linearScale', () => {
  it('maps domain to range', () => {
    const s = linearScale(0, 10, 100, 0);
    expect(s(0)).toBe(100);
    expect(s(5)).toBe(50);
    expect(s(10)).toBe(0);
    expect(linearScale(1, 1, 0, 10)(1)).toBe(5);
  });
});
