import { describe, expect, it } from 'vitest';
import * as engine from './index';

describe('engine entry point', () => {
  it('exposes the default model and training setup end to end', () => {
    const model = engine.createDefaultModel(1, 3, 2);
    const data = engine.makeSpiral(20, 3, 1);
    const session = new engine.TrainSession(model, data, engine.defaultTrainConfig(2));
    const result = session.run();
    expect(result.history).toHaveLength(2);
    const json = engine.serializeModel(model, { classes: ['a', 'b', 'c'] });
    const trace = engine.traceSample(engine.deserializeModel(json).model, [0.1, 0.2], 0);
    expect(trace.layers).toHaveLength(3);
    expect(engine.gradientNorms(model)).toHaveLength(3);
  });
});
