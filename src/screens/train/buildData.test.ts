import { describe, expect, it } from 'vitest';
import { ISL_PRESET } from '../../data/classes';
import type { Sample } from '../../data/types';
import { buildArrays, classesWithSamples } from './buildData';

const s = (id: string, classId: string): Sample => ({
  id,
  classId,
  sessionId: `${classId}-1`,
  handedness: 'Right',
  createdAt: 0,
  features: new Float32Array(63),
});

describe('train data', () => {
  it('uses classes with samples in preset order', () => {
    expect(classesWithSamples(ISL_PRESET, [s('1', 'C'), s('2', 'A'), s('3', 'none')])).toEqual([
      'A',
      'C',
      'none',
    ]);
  });

  it('keeps sample ids aligned with rows', () => {
    const d = buildArrays([s('1', 'C'), s('2', 'Q'), s('3', 'A')], ['A', 'C']);
    expect(d.sampleIds).toEqual(['1', '3']);
    expect(Array.from(d.y)).toEqual([1, 0]);
  });
});
