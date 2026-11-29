import { describe, expect, it } from 'vitest';
import { classCounts, splitBySession, toTrainingArrays } from './trainingSet';
import type { Sample } from './types';

const mk = (classId: string, sessionId: string, v: number): Sample => ({
  id: `${sessionId}-${v}`,
  classId,
  sessionId,
  handedness: 'Right',
  createdAt: v,
  features: new Float32Array(63).fill(v),
});

function lcg(seed: number) {
  let s = seed;
  return () => (s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32;
}

describe('toTrainingArrays', () => {
  it('packs rows and maps class ids', () => {
    const t = toTrainingArrays([mk('B', 's1', 1), mk('A', 's2', 2), mk('Q', 's3', 3)], ['A', 'B']);
    expect(Array.from(t.y)).toEqual([1, 0]);
    expect(t.X.length).toBe(126);
    expect(t.X[63]).toBe(2);
    expect(t.sessionIds).toEqual(['s1', 's2']);
  });
});

describe('splitBySession', () => {
  const samples: Sample[] = [];
  for (const cls of ['A', 'B', 'C']) {
    for (let s = 0; s < 4; s++) for (let f = 0; f < 5; f++) samples.push(mk(cls, `${cls}${s}`, f));
  }
  samples.push(mk('D', 'D0', 1)); // a class with only one session
  const t = toTrainingArrays(samples, ['A', 'B', 'C', 'D']);

  it('never puts one session on both sides', () => {
    const split = splitBySession(t.y, t.sessionIds, 0.25, lcg(1));
    const trainS = new Set(split.train.map((i) => t.sessionIds[i]));
    const valS = new Set(split.val.map((i) => t.sessionIds[i]));
    for (const s of valS) expect(trainS.has(s)).toBe(false);
    expect(split.train.length + split.val.length).toBe(t.y.length);
  });

  it('takes one validation session per class with enough sessions', () => {
    const split = splitBySession(t.y, t.sessionIds, 0.25, lcg(2));
    expect(split.valSessions).toHaveLength(3);
    expect(split.valSessions.some((s) => s.startsWith('D'))).toBe(false);
  });

  it('is deterministic for the same random source', () => {
    const a = splitBySession(t.y, t.sessionIds, 0.25, lcg(7));
    const b = splitBySession(t.y, t.sessionIds, 0.25, lcg(7));
    expect(a).toEqual(b);
  });
});

describe('classCounts', () => {
  it('counts', () => {
    expect(classCounts(Uint16Array.from([0, 2, 2]), 3)).toEqual([1, 0, 2]);
  });
});
