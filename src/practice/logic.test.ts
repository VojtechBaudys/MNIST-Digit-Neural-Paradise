import { describe, expect, it } from 'vitest';
import { PassDetector, pickNextLetter, ProbSmoother, smoothedPassRate, topK } from './logic';

describe('ProbSmoother', () => {
  it('starts at the first value and moves by alpha', () => {
    const s = new ProbSmoother(0.4);
    expect(Array.from(s.push([1, 0]))).toEqual([1, 0]);
    const v = s.push([0, 1]);
    expect(v[0]).toBeCloseTo(0.6);
    expect(v[1]).toBeCloseTo(0.4);
  });
});

describe('PassDetector', () => {
  it('passes after 600 ms at p ≥ 0.8, then cools down for 400 ms', () => {
    const d = new PassDetector();
    expect(d.update(0, 0.9)).toMatchObject({ phase: 'holding', attemptStarted: true, progress: 0 });
    expect(d.update(300, 0.85)).toMatchObject({ phase: 'holding', attemptStarted: false, progress: 0.5 });
    expect(d.update(600, 0.81)).toMatchObject({ phase: 'passed', justPassed: true });
    expect(d.update(700, 0.1)).toMatchObject({ phase: 'passed', justPassed: false });
    expect(d.update(1000, 0.1).phase).toBe('next');
  });

  it('dropping below the threshold restarts the hold', () => {
    const d = new PassDetector();
    d.update(0, 0.9);
    d.update(500, 0.5);
    expect(d.update(600, 0.9).progress).toBe(0);
    expect(d.update(1100, 0.9).phase).toBe('holding');
    expect(d.update(1200, 0.9).phase).toBe('passed');
  });

  it('no hand resets the hold and does not count as an attempt', () => {
    const d = new PassDetector();
    expect(d.update(0, null)).toMatchObject({ phase: 'no-hand', attemptStarted: false });
    expect(d.update(10, 0.2)).toMatchObject({ phase: 'searching', attemptStarted: true });
    d.update(20, 0.9);
    d.update(400, null);
    expect(d.update(500, 0.9).progress).toBe(0);
  });

  it('reset starts a new letter', () => {
    const d = new PassDetector();
    d.update(0, 0.9);
    d.update(700, 0.9);
    d.reset();
    expect(d.update(800, 0.9)).toMatchObject({ phase: 'holding', attemptStarted: true });
  });
});

describe('letter order', () => {
  it('treats unseen letters as weak', () => {
    expect(smoothedPassRate(undefined)).toBe(0.5);
    expect(smoothedPassRate({ attempts: 8, passes: 8 })).toBe(0.9);
  });

  it('prefers weak letters and avoids repeats', () => {
    const stats = { A: { attempts: 20, passes: 20 }, B: { attempts: 20, passes: 2 } };
    let s = 1;
    const rand = () => (s = (s * 16807) % 2147483647) / 2147483647;
    const counts: Record<string, number> = { A: 0, B: 0, C: 0 };
    for (let i = 0; i < 3000; i++) counts[pickNextLetter(['A', 'B', 'C'], stats, null, rand)!]!++;
    expect(counts.B!).toBeGreaterThan(counts.A! * 3);
    for (let i = 0; i < 50; i++) expect(pickNextLetter(['A', 'B'], stats, 'B', rand)).toBe('A');
    expect(pickNextLetter(['A'], stats, 'A', rand)).toBe('A');
    expect(pickNextLetter([], stats, null, rand)).toBeNull();
  });

  it('topK', () => {
    expect(topK([0.1, 0.5, 0.2, 0.9], 2)).toEqual([3, 1]);
  });
});
