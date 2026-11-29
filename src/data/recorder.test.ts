import { describe, expect, it } from 'vitest';
import { Recorder, rmsDistance } from './recorder';

const vec = (v: number) => new Float32Array(63).fill(v);

describe('Recorder', () => {
  it('keeps at most one frame per interval', () => {
    const r = new Recorder({ intervalMs: 100, minDistance: 0 });
    const kept = [];
    for (let t = 0; t < 1000; t += 33) {
      if (r.offer(vec(t), t) === 'keep') kept.push(t);
    }
    expect(kept.length).toBeGreaterThanOrEqual(7);
    expect(kept.length).toBeLessThanOrEqual(10);
    for (let i = 1; i < kept.length; i++) expect(kept[i]! - kept[i - 1]!).toBeGreaterThanOrEqual(100);
  });

  it('skips near-duplicate frames', () => {
    const r = new Recorder({ intervalMs: 0, minDistance: 0.05 });
    expect(r.offer(vec(1), 0)).toBe('keep');
    expect(r.offer(vec(1.01), 10)).toBe('duplicate');
    expect(r.offer(vec(1.2), 20)).toBe('keep');
  });

  it('rejects non-finite features', () => {
    const r = new Recorder();
    const bad = vec(0);
    bad[5] = Number.NaN;
    expect(r.offer(bad, 0)).toBe('invalid');
  });

  it('reset forgets the last frame', () => {
    const r = new Recorder({ intervalMs: 1000, minDistance: 0 });
    expect(r.offer(vec(0), 0)).toBe('keep');
    expect(r.offer(vec(1), 10)).toBe('too-soon');
    r.reset();
    expect(r.offer(vec(1), 20)).toBe('keep');
  });

  it('rmsDistance', () => {
    expect(rmsDistance(vec(0), vec(2))).toBeCloseTo(2);
    expect(rmsDistance(vec(0), new Float32Array(3))).toBe(Infinity);
  });
});
