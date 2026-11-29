/**
 * Single-sample forward/backward trace for Explain mode.
 *
 * `traceSample` runs the model's real `forward` and `backward` (batch size 1, inference mode, so no
 * dropout) and copies out every intermediate value. Explain mode must display these numbers rather
 * than recompute them, so what is shown is exactly what the engine computes.
 *
 * The model's weights are never modified. Its gradient buffers are restored afterwards; its
 * forward caches for batch size 1 are overwritten (they are scratch space).
 */
import type { ActivationName } from './activations';
import type { Dense } from './layers';
import { softmaxCrossEntropy } from './losses';
import type { Sequential } from './model';
import { type Mat, argmaxRow, zeros } from './tensor';

export interface LayerTrace {
  index: number;
  inputs: number;
  units: number;
  activation: ActivationName;
  /** Weights used, inputs x units row-major (`W[i * units + j]` is input i → unit j). Copy. */
  W: Float32Array;
  b: Float32Array;
  /** Layer input (length `inputs`). */
  x: Float32Array;
  /** Pre-activation `z = x·W + b` (length `units`). */
  z: Float32Array;
  /** Activation `a = f(z)`; for the last layer these are the logits. */
  a: Float32Array;
  /** dL/da arriving from the layer above (for the last layer: dL/dlogits = p − y). */
  dLda: Float32Array;
  /** dL/dz = dL/da ⊙ f'(z). */
  dLdz: Float32Array;
  /** dL/dW = xᵀ · dL/dz, same layout as `W`. */
  dLdW: Float32Array;
  dLdb: Float32Array;
}

export interface ForwardLayerValues {
  x: Float32Array;
  z: Float32Array;
  a: Float32Array;
}

export interface UpdatePreview {
  lr: number;
  /** Weights after one plain SGD step `W − lr · dL/dW` (no momentum, no L2), and the deltas. */
  layers: { W: Float32Array; b: Float32Array; deltaW: Float32Array; deltaB: Float32Array }[];
  /** Forward pass of the same sample through the updated weights. */
  forward: ForwardLayerValues[];
  logits: Float32Array;
  probabilities: Float32Array;
  loss: number;
  predicted: number;
}

export interface SampleTrace {
  input: Float32Array;
  yTrue: number;
  layers: LayerTrace[];
  logits: Float32Array;
  /** Softmax of the logits. */
  probabilities: Float32Array;
  /** Cross-entropy `−log p(yTrue)`. */
  loss: number;
  predicted: number;
  /**
   * Applies one plain SGD step with these gradients to a copy of the model and re-runs the forward
   * pass. The traced model is not modified.
   */
  applyUpdatePreview(lr: number): UpdatePreview;
}

function copyOf(m: Mat | null, what: string): Float32Array {
  if (!m) throw new Error(`traceSample: missing ${what}`);
  return Float32Array.from(m.data);
}

function inputMat(model: Sequential, x: ArrayLike<number>): Mat {
  if (x.length !== model.inputs)
    throw new Error(`traceSample: got ${x.length} features, expected ${model.inputs}`);
  const m = zeros(1, model.inputs);
  m.data.set(x);
  return m;
}

function forwardValues(layer: Dense): ForwardLayerValues {
  return { x: copyOf(layer.x, 'x'), z: copyOf(layer.z, 'z'), a: copyOf(layer.out, 'a') };
}

/** Traces one sample with true class `yTrue` through `model`. */
export function traceSample(model: Sequential, x: ArrayLike<number>, yTrue: number): SampleTrace {
  const k = model.numClasses;
  if (!(Number.isInteger(yTrue) && yTrue >= 0 && yTrue < k)) {
    throw new Error(`traceSample: yTrue ${yTrue} out of range for ${k} classes`);
  }
  const X = inputMat(model, x);
  const params = model.params();
  const savedGrads = params.map((p) => Float32Array.from(p.grad));

  const logits = model.forward(X, false);
  const probs = zeros(1, k);
  const dLdlogits = zeros(1, k);
  const loss = softmaxCrossEntropy(logits, [yTrue], probs, dLdlogits);
  const logitsCopy = Float32Array.from(logits.data);
  const predicted = argmaxRow(logits, 0);
  model.backward(dLdlogits);

  const layers: LayerTrace[] = model.layers.map((layer, index) => ({
    index,
    inputs: layer.inputs,
    units: layer.units,
    activation: layer.activation.name,
    W: Float32Array.from(layer.W.data),
    b: Float32Array.from(layer.b),
    ...forwardValues(layer),
    dLda: copyOf(layer.dLdOut, 'dLda'),
    dLdz: copyOf(layer.dLdz, 'dLdz'),
    dLdW: Float32Array.from(layer.dW.data),
    dLdb: Float32Array.from(layer.db),
  }));

  params.forEach((p, i) => p.grad.set(savedGrads[i] as Float32Array));

  const input = Float32Array.from(X.data);
  return {
    input,
    yTrue,
    layers,
    logits: logitsCopy,
    probabilities: Float32Array.from(probs.data),
    loss,
    predicted,
    applyUpdatePreview(lr: number): UpdatePreview {
      const copy = model.clone();
      const updated = copy.layers.map((layer, i) => {
        const t = layers[i] as LayerTrace;
        const deltaW = t.dLdW.map((g) => -lr * g);
        const deltaB = t.dLdb.map((g) => -lr * g);
        for (let j = 0; j < deltaW.length; j++) layer.W.data[j] = (t.W[j] as number) + (deltaW[j] as number);
        for (let j = 0; j < deltaB.length; j++) layer.b[j] = (t.b[j] as number) + (deltaB[j] as number);
        return { W: Float32Array.from(layer.W.data), b: Float32Array.from(layer.b), deltaW, deltaB };
      });
      const newLogits = copy.forward(inputMat(copy, input), false);
      const newProbs = zeros(1, k);
      const newLoss = softmaxCrossEntropy(newLogits, [yTrue], newProbs);
      return {
        lr,
        layers: updated,
        forward: copy.layers.map(forwardValues),
        logits: Float32Array.from(newLogits.data),
        probabilities: Float32Array.from(newProbs.data),
        loss: newLoss,
        predicted: argmaxRow(newLogits, 0),
      };
    },
  };
}
