import { describe, expect, it } from 'vitest';
import { SeriesBuffer } from './SeriesBuffer';

describe('SeriesBuffer', () => {
  it('appends past its capacity and tracks the extent', () => {
    const s = new SeriesBuffer(2);
    for (let i = 0; i < 100; i++) s.append(i, 100 - i);
    expect(s.length).toBe(100);
    expect(s.xs.length).toBeGreaterThanOrEqual(100);
    expect(s.xs[99]).toBe(99);
    expect(s.ys[0]).toBe(100);
    expect([s.minX, s.maxX, s.minY, s.maxY]).toEqual([0, 99, 1, 100]);
    expect(s.last()).toBe(1);
  });

  it('ignores non-finite values for the extent', () => {
    const s = new SeriesBuffer();
    s.append(0, Number.NaN);
    s.append(1, 0);
    s.append(2, 3);
    expect([s.minX, s.maxX, s.minY, s.maxY]).toEqual([1, 2, 0, 3]);
    expect(s.minPositiveY).toBe(3);
  });

  it('replaces its contents', () => {
    const s = new SeriesBuffer(1);
    s.append(5, 5);
    s.set([0, 1, 2], [3, 2, 1]);
    expect(s.length).toBe(3);
    expect([s.minX, s.maxX, s.minY, s.maxY]).toEqual([0, 2, 1, 3]);
    s.clear();
    expect(s.length).toBe(0);
    expect(Number.isNaN(s.last())).toBe(true);
  });
});
