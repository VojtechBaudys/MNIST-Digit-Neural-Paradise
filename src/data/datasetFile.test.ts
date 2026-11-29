import { describe, expect, it } from 'vitest';
import { decodeDataset, encodeDataset } from './datasetFile';
import type { Dataset } from './types';

function sampleDataset(): Dataset {
  const features = (seed: number) =>
    Float32Array.from({ length: 63 }, (_, i) => Math.sin(seed * 63 + i) * 1.7);
  return {
    classes: [
      { id: 'A', label: 'A', builtin: true },
      { id: 'custom:wave', label: 'Wave', builtin: false },
    ],
    sessions: [
      { id: 's1', classId: 'A', createdAt: 1 },
      { id: 's2', classId: 'custom:wave', createdAt: 2 },
    ],
    samples: [0, 1, 2].map((i) => ({
      id: `x${i}`,
      classId: i < 2 ? 'A' : 'custom:wave',
      sessionId: i < 2 ? 's1' : 's2',
      handedness: i % 2 ? 'Left' : 'Right',
      createdAt: 100 + i,
      features: features(i),
    })),
  };
}

describe('dataset file', () => {
  it('round-trips exactly', () => {
    const ds = sampleDataset();
    const back = decodeDataset(encodeDataset(ds));
    expect(back.classes).toEqual(ds.classes);
    expect(back.sessions).toEqual(ds.sessions);
    expect(back.samples.map((s) => ({ ...s, features: Array.from(s.features) }))).toEqual(
      ds.samples.map((s) => ({ ...s, features: Array.from(s.features) })),
    );
    // Bit-exact features.
    back.samples.forEach((s, i) => {
      expect(new Uint8Array(s.features.buffer)).toEqual(new Uint8Array(ds.samples[i]!.features.buffer));
    });
  });

  it('round-trips an empty dataset', () => {
    expect(decodeDataset(encodeDataset({ classes: [], sessions: [], samples: [] }))).toEqual({
      classes: [],
      sessions: [],
      samples: [],
    });
  });

  it('rejects foreign or broken files with a message', () => {
    expect(() => decodeDataset('nope')).toThrow('not valid JSON');
    expect(() => decodeDataset('{"format":"other"}')).toThrow('not a handnet dataset');
    const json = JSON.parse(encodeDataset(sampleDataset())) as Record<string, unknown>;
    expect(() => decodeDataset(JSON.stringify({ ...json, features: '' }))).toThrow('feature block');
    const badClass = { ...json, classes: [] };
    expect(() => decodeDataset(JSON.stringify(badClass))).toThrow('unknown class');
  });
});
