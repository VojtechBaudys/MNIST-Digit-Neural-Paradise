import { describe, expect, it } from 'vitest';
import { ISL_PRESET, ISL_STATIC_LETTERS, makeCustomClass } from './classes';

describe('ISL classes', () => {
  it('has 23 static letters without J, X and Z', () => {
    expect(ISL_STATIC_LETTERS).toHaveLength(23);
    expect(ISL_STATIC_LETTERS).not.toContain('J');
    expect(ISL_STATIC_LETTERS).not.toContain('X');
    expect(ISL_STATIC_LETTERS).not.toContain('Z');
  });

  it('preset has 24 classes ending with none', () => {
    expect(ISL_PRESET).toHaveLength(24);
    expect(ISL_PRESET.at(-1)?.id).toBe('none');
    expect(new Set(ISL_PRESET.map((c) => c.id)).size).toBe(24);
  });

  it('validates custom classes', () => {
    const ok = makeCustomClass(' Thumbs up ', ISL_PRESET);
    expect(ok).toEqual({ id: 'custom:thumbs up', label: 'Thumbs up', builtin: false });
    expect(typeof makeCustomClass('', ISL_PRESET)).toBe('string');
    expect(typeof makeCustomClass('a/b', ISL_PRESET)).toBe('string');
    expect(typeof makeCustomClass('a', ISL_PRESET)).toBe('string'); // clashes with letter A
  });
});
