import { describe, expect, it } from 'vitest';
import { LOW_LIGHT_LUMA, meanLuma } from './brightness';

describe('meanLuma', () => {
  it('is 0 for black, 255 for white and in between for grey', () => {
    expect(meanLuma([0, 0, 0, 255, 0, 0, 0, 255])).toBe(0);
    expect(meanLuma([255, 255, 255, 255])).toBeCloseTo(255);
    expect(meanLuma([100, 100, 100, 255])).toBeCloseTo(100);
  });

  it('weights green most', () => {
    expect(meanLuma([0, 255, 0, 255])).toBeGreaterThan(meanLuma([255, 0, 0, 255]));
    expect(meanLuma([0, 0, 255, 255])).toBeLessThan(LOW_LIGHT_LUMA);
  });

  it('handles empty input', () => {
    expect(meanLuma([])).toBe(0);
  });
});
