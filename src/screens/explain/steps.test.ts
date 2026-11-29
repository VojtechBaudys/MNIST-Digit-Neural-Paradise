import { describe, expect, it } from 'vitest';
import { STEP_COUNT, clampStep, nextStep, prevStep, stepAnnouncement, stepForKey } from './steps';

describe('steps', () => {
  it('has the six steps of the plan', () => {
    expect(STEP_COUNT).toBe(6);
  });

  it('clamps navigation at both ends', () => {
    expect(prevStep(0)).toBe(0);
    expect(nextStep(0)).toBe(1);
    expect(nextStep(5)).toBe(5);
    expect(clampStep(-3)).toBe(0);
    expect(clampStep(9)).toBe(5);
    expect(clampStep(Number.NaN)).toBe(0);
  });

  it('maps arrow, Home and End keys', () => {
    expect(stepForKey('ArrowRight', 2)).toBe(3);
    expect(stepForKey('ArrowLeft', 2)).toBe(1);
    expect(stepForKey('Home', 4)).toBe(0);
    expect(stepForKey('End', 1)).toBe(5);
    expect(stepForKey('a', 1)).toBeNull();
  });

  it('announces the current step', () => {
    expect(stepAnnouncement(2)).toBe('Step 3 of 6: Softmax');
  });
});
