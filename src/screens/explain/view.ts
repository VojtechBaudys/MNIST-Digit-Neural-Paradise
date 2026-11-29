/**
 * The Explain view model: every number the Explain screen shows, taken from one `traceSample`
 * call (and its `applyUpdatePreview` for the update step). Values are copied, never recomputed,
 * so the screen shows exactly what the engine computed. The only arithmetic here is the
 * per-term products wᵢ·xᵢ of the displayed weights and inputs, and the remainder that makes the
 * shown sum add up to the engine's z.
 */
import type { ActivationName, LayerTrace, SampleTrace, UpdatePreview } from '../../engine';
import { LANDMARK_NAMES } from '../../features/landmarks';
import type { NetworkData } from '../../viz/NetworkGraph';

const AXES = ['x', 'y', 'z'] as const;

/** Number of z terms shown before "+ N more". */
export const TERMS_SHOWN = 8;
/** Rows of the output gradient table. */
export const OUTPUT_ROWS = 10;
/** Units listed per layer in the backward step. */
export const BACKWARD_UNITS = 4;

export interface ExplainOptions {
  /** Layer index into `trace.layers`. */
  layer: number;
  /** Unit index in that layer. */
  neuron: number;
  /** Learning rate for the update step. */
  lr: number;
  /** Display label per output class, in model order. */
  classLabels?: readonly string[];
}

export interface LandmarkRow {
  index: number;
  name: string;
  x: number;
  y: number;
  z: number;
}

export interface Term {
  /** Input index i. */
  index: number;
  label: string;
  x: number;
  w: number;
  /** wᵢ·xᵢ */
  product: number;
}

export interface NeuronView {
  layer: number;
  neuron: number;
  activation: ActivationName;
  inputs: number;
  units: number;
  /** The largest |wᵢ·xᵢ| terms, largest first. */
  terms: Term[];
  /** Number of terms not shown. */
  restCount: number;
  /** Sum of the terms not shown, defined so that Σ terms + rest + b equals the engine's z. */
  restValue: number;
  bias: number;
  z: number;
  a: number;
}

export interface ClassRow {
  index: number;
  label: string;
  logit: number;
  p: number;
  predicted: boolean;
  isTrue: boolean;
}

export interface OutputGradRow {
  index: number;
  label: string;
  p: number;
  /** One-hot target. */
  y: 0 | 1;
  dLdz: number;
}

export interface UnitGrad {
  unit: number;
  dLda: number;
  dLdz: number;
}

export interface LayerGradView {
  layer: number;
  activation: ActivationName;
  units: number;
  /** Units with the largest |dL/dz|. */
  top: UnitGrad[];
  /** The selected neuron, when it is in this layer. */
  selected: UnitGrad | null;
}

export interface WeightUpdateRow {
  index: number;
  label: string;
  before: number;
  grad: number;
  delta: number;
  after: number;
}

export interface ExplainView {
  input: { features: Float32Array; landmarks: LandmarkRow[] };
  neuron: NeuronView;
  softmax: { rows: ClassRow[]; predicted: number; predictedLabel: string };
  loss: { trueIndex: number; trueLabel: string; pTrue: number; loss: number };
  backward: {
    output: OutputGradRow[];
    outputRest: number;
    /** Last layer first, the order the gradient flows. */
    layers: LayerGradView[];
    graph: NetworkData;
  };
  update: {
    lr: number;
    weights: WeightUpdateRow[];
    bias: Omit<WeightUpdateRow, 'index' | 'label'>;
    zBefore: number;
    zAfter: number;
    lossBefore: number;
    lossAfter: number;
    /** lossAfter − lossBefore */
    lossChange: number;
    pTrueBefore: number;
    pTrueAfter: number;
    predictedAfter: number;
    predictedAfterLabel: string;
  };
}

const at = (a: ArrayLike<number>, i: number): number => a[i] ?? Number.NaN;

/** "thumb tip y" for input features, "layer 1 unit 12" for hidden inputs. */
export function inputLabel(layer: number, i: number): string {
  if (layer === 0)
    return `${LANDMARK_NAMES[Math.floor(i / 3)] ?? `landmark ${Math.floor(i / 3)}`} ${AXES[i % 3]}`;
  return `layer ${layer} unit ${i}`;
}

export function classLabel(labels: readonly string[] | undefined, i: number): string {
  return labels?.[i] ?? `class ${i}`;
}

/** Indices of the `count` largest |values|, largest first; ties keep the lower index first. */
export function topByMagnitude(n: number, value: (i: number) => number, count: number): number[] {
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => Math.abs(value(b)) - Math.abs(value(a)) || a - b);
  return idx.slice(0, Math.max(0, count));
}

/** The default neuron of a layer: the most active one (largest a, ties to the lower index). */
export function defaultNeuron(layer: LayerTrace): number {
  let best = 0;
  for (let j = 1; j < layer.units; j++) if (at(layer.a, j) > at(layer.a, best)) best = j;
  return best;
}

/** z = Σ wᵢxᵢ + b for unit `j` of `layer`, with the top terms and an exact remainder. */
export function neuronView(layer: LayerTrace, j: number, count = TERMS_SHOWN): NeuronView {
  const { inputs, units } = layer;
  const product = (i: number) => at(layer.W, i * units + j) * at(layer.x, i);
  const top = topByMagnitude(inputs, product, count);
  const terms = top.map((i) => ({
    index: i,
    label: inputLabel(layer.index, i),
    x: at(layer.x, i),
    w: at(layer.W, i * units + j),
    product: product(i),
  }));
  const bias = at(layer.b, j);
  const z = at(layer.z, j);
  const shown = terms.reduce((s, t) => s + t.product, 0);
  return {
    layer: layer.index,
    neuron: j,
    activation: layer.activation,
    inputs,
    units,
    terms,
    restCount: inputs - terms.length,
    restValue: z - bias - shown,
    bias,
    z,
    a: at(layer.a, j),
  };
}

/** [input, hidden activations…, probabilities]: one array per graph column. */
function graphActivations(trace: SampleTrace): Float32Array[] {
  return [trace.input, ...trace.layers.slice(0, -1).map((l) => l.a), trace.probabilities];
}

function unitGrad(layer: LayerTrace, unit: number): UnitGrad {
  return { unit, dLda: at(layer.dLda, unit), dLdz: at(layer.dLdz, unit) };
}

export function buildExplainView(
  trace: SampleTrace,
  options: ExplainOptions,
  preview: UpdatePreview = trace.applyUpdatePreview(options.lr),
): ExplainView {
  const { classLabels } = options;
  const last = trace.layers.at(-1);
  const layer = trace.layers[options.layer];
  if (!layer || !last) throw new Error(`buildExplainView: no layer ${options.layer}`);
  const neuronIdx = Math.min(Math.max(0, Math.trunc(options.neuron)), layer.units - 1);
  const k = trace.probabilities.length;

  const landmarks: LandmarkRow[] = Array.from({ length: Math.floor(trace.input.length / 3) }, (_, l) => ({
    index: l,
    name: LANDMARK_NAMES[l] ?? `landmark ${l}`,
    x: at(trace.input, l * 3),
    y: at(trace.input, l * 3 + 1),
    z: at(trace.input, l * 3 + 2),
  }));

  const neuron = neuronView(layer, neuronIdx);

  const rows: ClassRow[] = Array.from({ length: k }, (_, c) => ({
    index: c,
    label: classLabel(classLabels, c),
    logit: at(trace.logits, c),
    p: at(trace.probabilities, c),
    predicted: c === trace.predicted,
    isTrue: c === trace.yTrue,
  })).sort((a, b) => b.p - a.p || a.index - b.index);

  const outputTop = topByMagnitude(k, (c) => at(last.dLdz, c), OUTPUT_ROWS);
  const output: OutputGradRow[] = outputTop.map((c) => ({
    index: c,
    label: classLabel(classLabels, c),
    p: at(trace.probabilities, c),
    y: c === trace.yTrue ? 1 : 0,
    dLdz: at(last.dLdz, c),
  }));

  const layers: LayerGradView[] = [...trace.layers].reverse().map((l) => ({
    layer: l.index,
    activation: l.activation,
    units: l.units,
    top: topByMagnitude(l.units, (u) => at(l.dLdz, u), BACKWARD_UNITS).map((u) => unitGrad(l, u)),
    selected: l.index === layer.index ? unitGrad(l, neuronIdx) : null,
  }));

  const graph: NetworkData = {
    layers: trace.layers.map((l) => ({ in: l.inputs, out: l.units, W: l.W, b: l.b })),
    grads: trace.layers.map((l) => l.dLdW),
    activations: graphActivations(trace),
    ...(classLabels ? { outputLabels: classLabels } : {}),
  };

  const updated = preview.layers[layer.index];
  const forward = preview.forward[layer.index];
  if (!updated || !forward) throw new Error('buildExplainView: update preview has no such layer');
  const weights: WeightUpdateRow[] = neuron.terms.map((t) => {
    const w = t.index * layer.units + neuronIdx;
    return {
      index: t.index,
      label: t.label,
      before: at(layer.W, w),
      grad: at(layer.dLdW, w),
      delta: at(updated.deltaW, w),
      after: at(updated.W, w),
    };
  });

  return {
    input: { features: trace.input, landmarks },
    neuron,
    softmax: {
      rows,
      predicted: trace.predicted,
      predictedLabel: classLabel(classLabels, trace.predicted),
    },
    loss: {
      trueIndex: trace.yTrue,
      trueLabel: classLabel(classLabels, trace.yTrue),
      pTrue: at(trace.probabilities, trace.yTrue),
      loss: trace.loss,
    },
    backward: { output, outputRest: k - output.length, layers, graph },
    update: {
      lr: preview.lr,
      weights,
      bias: {
        before: at(layer.b, neuronIdx),
        grad: at(layer.dLdb, neuronIdx),
        delta: at(updated.deltaB, neuronIdx),
        after: at(updated.b, neuronIdx),
      },
      zBefore: neuron.z,
      zAfter: at(forward.z, neuronIdx),
      lossBefore: trace.loss,
      lossAfter: preview.loss,
      lossChange: preview.loss - trace.loss,
      pTrueBefore: at(trace.probabilities, trace.yTrue),
      pTrueAfter: at(preview.probabilities, trace.yTrue),
      predictedAfter: preview.predicted,
      predictedAfterLabel: classLabel(classLabels, preview.predicted),
    },
  };
}
