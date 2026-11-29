import { describe, expect, it } from 'vitest';
import { fmt, fmtPct, fmtTerm, parseFmt } from './format';

describe('fmt', () => {
  it('uses fixed decimals and a real minus sign', () => {
    expect(fmt(0.123456)).toBe('0.1235');
    expect(fmt(-1.5)).toBe('−1.5000');
    expect(fmt(0)).toBe('0.0000');
    expect(fmt(2, 2)).toBe('2.00');
  });

  it('switches to an exponent for values too small to show', () => {
    expect(fmt(0.0000321)).toBe('3.21e−5');
    expect(fmt(-0.0000321)).toBe('−3.21e−5');
  });

  it('round-trips through parseFmt', () => {
    for (const v of [0.1234, -1.5, 0.0000321, -0.0000321]) {
      expect(parseFmt(fmt(v))).toBeCloseTo(v, 6);
    }
  });

  it('handles non-finite values', () => {
    expect(fmt(Number.NaN)).toBe('—');
    expect(fmt(Number.POSITIVE_INFINITY)).toBe('∞');
  });
});

describe('fmtTerm and fmtPct', () => {
  it('formats sum terms with a spaced operator', () => {
    expect(fmtTerm(0.5)).toBe('+ 0.5000');
    expect(fmtTerm(-0.5)).toBe('− 0.5000');
  });

  it('formats probabilities as percentages', () => {
    expect(fmtPct(0.4213)).toBe('42.1 %');
  });
});
