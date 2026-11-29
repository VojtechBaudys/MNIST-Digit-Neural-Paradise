import { describe, expect, it } from 'vitest';
import { createDefaultModel, Sequential } from '../../engine';
import type { SnapshotMsg } from '../../workers/protocol';
import { dataFromModel, dataFromSnapshot, liveActivations, loadSnapshotInto } from './graphData';

function snapshotOf(model: Sequential): SnapshotMsg {
  return {
    type: 'snapshot',
    step: 1,
    weights: model.layers.map((l) => l.W.data.slice()),
    biases: model.layers.map((l) => l.b.slice()),
    grads: model.layers.map((l) => l.dW.data.slice()),
    gradNorms: [],
    histograms: [],
    sampleActivations: [new Float32Array(63), ...model.layers.map((l) => new Float32Array(l.units).fill(1))],
  };
}

describe('graph data', () => {
  const model = createDefaultModel(3, 4);
  const x = Float32Array.from({ length: 63 }, (_, i) => Math.sin(i));

  it('maps snapshots to layers and turns logits into probabilities', () => {
    const d = dataFromSnapshot(snapshotOf(model), ['A', 'B', 'C', 'D']);
    expect(d.layers.map((l) => [l.in, l.out])).toEqual([
      [63, 64],
      [64, 32],
      [32, 4],
    ]);
    const probs = d.activations!.at(-1)!;
    expect(probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
    expect(probs[0]).toBeCloseTo(0.25, 5);
  });

  it('live activations end with the model probabilities', () => {
    const acts = liveActivations(model, x);
    expect(acts.map((a) => a.length)).toEqual([63, 64, 32, 4]);
    expect(Array.from(acts.at(-1)!)).toEqual(Array.from(model.predict(x)).map((v) => expect.closeTo(v, 6)));
  });

  it('loads snapshot weights into another model', () => {
    const copy = new Sequential(model.arch, 99);
    loadSnapshotInto(copy, snapshotOf(model));
    expect(Array.from(copy.predict(x))).toEqual(Array.from(model.predict(x)));
    expect(dataFromModel(copy, []).layers[0]!.W).toBe(copy.layers[0]!.W.data);
  });
});
