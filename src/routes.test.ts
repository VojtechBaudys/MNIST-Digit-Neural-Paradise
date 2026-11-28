import { describe, expect, it } from 'vitest';
import { parseRoute } from './routes';

describe('parseRoute', () => {
  it('reads the screen from the hash', () => {
    expect(parseRoute('#/train')).toBe('train');
    expect(parseRoute('#collect')).toBe('collect');
    expect(parseRoute('#/explain?sample=3')).toBe('explain');
  });

  it('falls back to practice', () => {
    expect(parseRoute('')).toBe('practice');
    expect(parseRoute('#/nope')).toBe('practice');
  });
});
