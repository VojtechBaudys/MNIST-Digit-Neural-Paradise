import { describe, expect, it } from 'vitest';
import { FALLBACK_THEME, font, parseRgb, readTheme, withAlpha } from './theme';

describe('theme', () => {
  it('falls back to the token values without a DOM', () => {
    expect(readTheme()).toEqual(FALLBACK_THEME);
    expect(FALLBACK_THEME.accent).toBe('#d7261e');
  });

  it('parses hex and rgb colours', () => {
    expect(parseRgb('#d7261e')).toEqual([215, 38, 30]);
    expect(parseRgb('#111')).toEqual([17, 17, 17]);
    expect(parseRgb(' rgb(1, 2, 3) ')).toEqual([1, 2, 3]);
    expect(parseRgb('rgba(4 5 6 / 0.5)')).toEqual([4, 5, 6]);
    expect(parseRgb('red')).toBeNull();
  });

  it('applies alpha', () => {
    expect(withAlpha('#d7261e', 0.5)).toBe('rgba(215, 38, 30, 0.5)');
    expect(withAlpha('#111111', 2)).toBe('rgba(17, 17, 17, 1)');
    expect(withAlpha('#111111', -1)).toBe('rgba(17, 17, 17, 0)');
    expect(withAlpha('currentColor', 0.5)).toBe('currentColor');
  });

  it('builds font shorthands', () => {
    expect(font(FALLBACK_THEME, 11)).toBe("400 11px 'IBM Plex Mono', ui-monospace, monospace");
    expect(font(FALLBACK_THEME, 13, 'sans', 700)).toBe("700 13px 'Archivo', system-ui, sans-serif");
  });
});
