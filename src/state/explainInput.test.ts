import { describe, expect, it } from 'vitest';
import { useExplainInput } from './explainInput';

describe('useExplainInput', () => {
  it('stores and clears the input handed over by another screen', () => {
    expect(useExplainInput.getState().input).toBeNull();
    const features = new Float32Array(63).fill(0.5);
    useExplainInput.getState().setExplainInput({ features, classId: 'A', source: 'practice' });
    const input = useExplainInput.getState().input;
    expect(input?.features).toBe(features);
    expect(input?.classId).toBe('A');
    expect(input?.source).toBe('practice');
    useExplainInput.getState().setExplainInput(null);
    expect(useExplainInput.getState().input).toBeNull();
  });
});
