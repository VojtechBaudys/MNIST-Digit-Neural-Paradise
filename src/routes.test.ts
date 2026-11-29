import { describe, expect, it } from 'vitest';
import { hashParam, parseRoute } from './routes';

describe('hashParam', () => {
  it('reads a query parameter after the route', () => {
    expect(hashParam('#/explain?sample=abc-1', 'sample')).toBe('abc-1');
    expect(hashParam('#/explain?x=1&sample=a%20b', 'sample')).toBe('a b');
  });

  it('returns null when missing or empty', () => {
    expect(hashParam('#/explain', 'sample')).toBeNull();
    expect(hashParam('#/explain?sample=', 'sample')).toBeNull();
    expect(hashParam('', 'sample')).toBeNull();
  });
});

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
