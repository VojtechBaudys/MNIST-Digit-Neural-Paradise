import { softmaxRows, mat, type Sequential } from '../../engine';
import type { NetworkData } from '../../viz/NetworkGraph';
import type { SnapshotMsg } from '../../workers/protocol';

/** Network graph data from a worker snapshot. The output column shows probabilities. */
export function dataFromSnapshot(snap: SnapshotMsg, labels: readonly string[]): NetworkData {
  const layers = snap.weights.map((W, i) => {
    const b = snap.biases[i]!;
    return { in: W.length / b.length, out: b.length, W, b };
  });
  const activations = snap.sampleActivations.length ? withProbabilities(snap.sampleActivations) : undefined;
  return { layers, grads: snap.grads, ...(activations ? { activations } : {}), outputLabels: labels };
}

/** Network graph data from a model (weights are live views, not copies). */
export function dataFromModel(model: Sequential, labels: readonly string[]): NetworkData {
  return {
    layers: model.layers.map((l) => ({ in: l.inputs, out: l.units, W: l.W.data, b: l.b })),
    outputLabels: labels,
  };
}

/** Runs one sample through `model` and returns [input, hidden…, probabilities] as copies. */
export function liveActivations(model: Sequential, x: Float32Array): Float32Array[] {
  model.forward(mat(1, x.length, x));
  const acts = [
    x.slice(),
    ...model.layers.map((l) => (l.a ? l.a.data.slice(0, l.units) : new Float32Array(l.units))),
  ];
  return withProbabilities(acts);
}

/** Replaces the last entry (logits) with softmax probabilities. */
function withProbabilities(acts: readonly Float32Array[]): Float32Array[] {
  const out = [...acts];
  const logits = out.at(-1);
  if (logits) {
    const p = mat(1, logits.length);
    softmaxRows(mat(1, logits.length, logits.slice()), p);
    out[out.length - 1] = p.data;
  }
  return out;
}

/** Copies snapshot weights into `model` (params order: W then b per layer). */
export function loadSnapshotInto(model: Sequential, snap: SnapshotMsg): void {
  const flat = new Float32Array(model.paramCount);
  let off = 0;
  snap.weights.forEach((W, i) => {
    flat.set(W, off);
    off += W.length;
    const b = snap.biases[i]!;
    flat.set(b, off);
    off += b.length;
  });
  model.setWeights(flat);
}
