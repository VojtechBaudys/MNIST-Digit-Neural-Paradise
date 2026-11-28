import { describe, expect, it } from 'vitest';
import { numericGradient, relativeError } from './gradcheck';

describe('gradcheck', () => {
  it('differentiates a quadratic and restores the input', () => {
    const x = new Float32Array([1, -2, 0.5]);
    const loss = (): number => x.reduce((s, v) => s + v * v, 0);
    const g = numericGradient(loss, x);
    expect(Array.from(x)).toEqual([1, -2, 0.5]);
    expect(relativeError(g, [2, -4, 1])).toBeLessThan(1e-4);
  });

  it('measures relative error', () => {
    expect(relativeError([0, 0], [0, 0])).toBe(0);
    expect(relativeError([1, 0], [1, 0])).toBe(0);
    expect(relativeError([1, 0], [-1, 0])).toBe(1);
    expect(() => relativeError([1], [1, 2])).toThrow();
  });
});
