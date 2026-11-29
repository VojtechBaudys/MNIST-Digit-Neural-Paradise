import { describe, expect, it } from 'vitest';
import { barLength, barMax } from './bars';

describe('bars', () => {
  const data = [
    { label: 'A', value: 3 },
    { label: 'B', value: Number.NaN },
    { label: 'C', value: 12 },
  ];

  it('uses the given max or the largest finite value', () => {
    expect(barMax(data)).toBe(12);
    expect(barMax(data, 1)).toBe(1);
    expect(barMax(data, 0)).toBe(12);
    expect(barMax([])).toBe(1);
    expect(barMax([{ label: 'x', value: 0 }])).toBe(1);
  });

  it('clamps bar lengths', () => {
    expect(barLength(6, 12, 100)).toBe(50);
    expect(barLength(20, 12, 100)).toBe(100);
    expect(barLength(-1, 12, 100)).toBe(0);
    expect(barLength(Number.NaN, 12, 100)).toBe(0);
    expect(barLength(5, 0, 100)).toBe(0);
  });
});
