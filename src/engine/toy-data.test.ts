import { describe, expect, it } from 'vitest';
import { makeSpiral, makeXor } from './toy-data';

describe('toy data', () => {
  it('builds xor', () => {
    const { X, y } = makeXor();
    expect(X.rows).toBe(4);
    expect(Array.from(y)).toEqual([0, 1, 1, 0]);
  });

  it('builds a deterministic spiral with balanced classes inside the unit disc', () => {
    const a = makeSpiral(50, 3, 4);
    const b = makeSpiral(50, 3, 4);
    expect(a.X.rows).toBe(150);
    expect(Array.from(a.X.data)).toEqual(Array.from(b.X.data));
    for (let c = 0; c < 3; c++) expect(a.y.filter((v) => v === c).length).toBe(50);
    for (let i = 0; i < a.X.rows; i++) {
      expect(Math.hypot(a.X.data[2 * i] ?? 0, a.X.data[2 * i + 1] ?? 0)).toBeLessThanOrEqual(1 + 1e-6);
    }
  });
});
