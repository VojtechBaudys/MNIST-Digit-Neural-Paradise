/**
 * Pure model of the network graph: plain input types, the 63 -> 21 input aggregation,
 * per-mode edge values, layout, hit testing and node details. No DOM.
 */

import { topKIndices } from './topk';

/** One dense layer. `W` is row-major in×out: `W[i * out + j]` connects input i to unit j. */
export interface LayerWeights {
  in: number;
  out: number;
  W: Float32Array;
  b: Float32Array;
}

export interface NetworkData {
  layers: readonly LayerWeights[];
  /** dL/dW per layer, same shape as `W` (gradients mode). */
  grads?: readonly Float32Array[];
  /**
   * Activations per column: `[input, hidden..., output]`, so `layers.length + 1` arrays.
   * The input is the 63 normalized features, the output the softmax probabilities.
   */
  activations?: readonly Float32Array[];
  /** Output class labels, e.g. the ISL letters. */
  outputLabels?: readonly string[];
}

export type GraphMode = 'weights' | 'gradients' | 'live';

/**
 * Input features are landmark-major and interleaved: `[x0, y0, z0, x1, y1, z1, ...]`,
 * so landmark l owns features 3l, 3l + 1 and 3l + 2.
 */
export const INPUT_GROUP = 3;
const AXES = ['x', 'y', 'z'];

/**
 * Collapses groups of `group` consecutive input rows into one row. The magnitude is the L2
 * norm of the group (how strongly the landmark as a 3D point feeds unit j, independent of
 * the coordinate axes and without +/- cancellation); the sign is that of the component
 * with the largest |value|, so the colour still shows the dominant direction.
 * `get(k)` reads the source value at flat row-major index k of an inCount×out matrix.
 */
export function aggregateRows(
  get: (k: number) => number,
  inCount: number,
  out: number,
  group = INPUT_GROUP,
  target?: Float32Array,
): Float32Array {
  const groups = Math.floor(inCount / group);
  const result = target && target.length >= groups * out ? target : new Float32Array(groups * out);
  for (let g = 0; g < groups; g++) {
    for (let j = 0; j < out; j++) {
      let sq = 0;
      let dom = 0;
      for (let a = 0; a < group; a++) {
        const v = get((g * group + a) * out + j);
        sq += v * v;
        if (Math.abs(v) > Math.abs(dom)) dom = v;
      }
      const norm = Math.sqrt(sq);
      result[g * out + j] = dom < 0 ? -norm : norm;
    }
  }
  return result;
}

/** Signed-L2 aggregation of a 63×out weight matrix to 21×out. See `aggregateRows`. */
export function aggregateInputWeights(W: Float32Array, inCount: number, out: number, group = INPUT_GROUP) {
  return aggregateRows((k) => W[k] ?? 0, inCount, out, group);
}

/** L2 norm of each group of input values; for wrist-relative features, the landmark's distance from the wrist. */
export function aggregateInputActivations(a: ArrayLike<number>, group = INPUT_GROUP, target?: Float32Array) {
  const groups = Math.floor(a.length / group);
  const result = target && target.length >= groups ? target : new Float32Array(groups);
  for (let g = 0; g < groups; g++) {
    let sq = 0;
    for (let k = 0; k < group; k++) sq += (a[g * group + k] ?? 0) ** 2;
    result[g] = Math.sqrt(sq);
  }
  return result;
}

/** Node counts per column as drawn. */
export function columnSizes(data: NetworkData, grouped: boolean): number[] {
  const first = data.layers[0];
  if (!first) return [];
  const inputs = grouped ? Math.floor(first.in / INPUT_GROUP) : first.in;
  return [inputs, ...data.layers.map((l) => l.out)];
}

/**
 * Edge values for one layer as drawn: the weight, the weight gradient, or in live mode the
 * contribution a_i * w_ij of the current sample. Missing gradients or activations fall back
 * to weights. Writes into `target` when it is large enough.
 */
export function layerEdgeValues(
  data: NetworkData,
  layer: number,
  mode: GraphMode,
  grouped: boolean,
  target?: Float32Array,
): Float32Array {
  const l = data.layers[layer];
  if (!l) return new Float32Array(0);
  const grad = data.grads?.[layer];
  const act = data.activations?.[layer];
  let get: (k: number) => number;
  if (mode === 'gradients' && grad) get = (k) => grad[k] ?? 0;
  else if (mode === 'live' && act) get = (k) => (act[Math.floor(k / l.out)] ?? 0) * (l.W[k] ?? 0);
  else get = (k) => l.W[k] ?? 0;
  if (layer === 0 && grouped) return aggregateRows(get, l.in, l.out, INPUT_GROUP, target);
  const n = l.in * l.out;
  const result = target && target.length >= n ? target : new Float32Array(n);
  for (let k = 0; k < n; k++) result[k] = get(k);
  return result;
}

/** Column activations as drawn (input aggregated when grouped), or null when unknown. */
export function columnActivations(
  data: NetworkData,
  column: number,
  grouped: boolean,
): ArrayLike<number> | null {
  const a = data.activations?.[column];
  if (!a) return null;
  return column === 0 && grouped ? aggregateInputActivations(a) : a;
}

export interface GraphColumn {
  x: number;
  /** y of the first node centre. */
  y0: number;
  /** Vertical distance between node centres. */
  spacing: number;
  count: number;
}

export interface GraphLayout {
  columns: GraphColumn[];
  /** Square node edge length. */
  node: number;
  width: number;
  height: number;
}

export const GRAPH_MARGIN = { top: 10, right: 34, bottom: 26, left: 12 };
const MAX_SPACING = 22;

/** Columns evenly spaced across the width; nodes evenly spaced and centred in each column. */
export function computeLayout(sizes: readonly number[], width: number, height: number): GraphLayout {
  const { top, right, bottom, left } = GRAPH_MARGIN;
  const innerW = Math.max(0, width - left - right);
  const innerH = Math.max(0, height - top - bottom);
  let minSpacing = MAX_SPACING;
  const columns = sizes.map((count, c) => {
    const x = sizes.length > 1 ? left + (innerW * c) / (sizes.length - 1) : left + innerW / 2;
    const spacing = count > 1 ? Math.min(MAX_SPACING, innerH / (count - 1)) : 0;
    if (count > 1) minSpacing = Math.min(minSpacing, spacing);
    const y0 = top + (innerH - spacing * Math.max(0, count - 1)) / 2;
    return { x, y0, spacing, count };
  });
  const node = Math.max(2, Math.min(10, minSpacing * 0.6));
  return { columns, node, width, height };
}

export interface NodeRef {
  layer: number;
  index: number;
}

/** The node under (x, y), with `slack` px of tolerance around small nodes. O(columns). */
export function hitTestNode(layout: GraphLayout, x: number, y: number, slack = 4): NodeRef | null {
  const half = layout.node / 2 + slack;
  for (let c = 0; c < layout.columns.length; c++) {
    const col = layout.columns[c];
    if (!col || col.count === 0 || Math.abs(x - col.x) > half) continue;
    const i = col.spacing > 0 ? Math.round((y - col.y0) / col.spacing) || 0 : 0;
    if (i < 0 || i >= col.count) return null;
    const cy = col.y0 + i * col.spacing;
    const tol = col.spacing > 0 ? Math.min(col.spacing / 2, half) : half;
    return Math.abs(y - cy) <= tol ? { layer: c, index: i } : null;
  }
  return null;
}

/** Node centre in CSS pixels. */
export function nodePosition(layout: GraphLayout, layer: number, index: number): [number, number] {
  const col = layout.columns[layer];
  return col ? [col.x, col.y0 + index * col.spacing] : [0, 0];
}

/** Keyboard navigation between nodes. Left/right keep the relative position in the column. */
export function moveNode(node: NodeRef | null, key: string, sizes: readonly number[]): NodeRef | null {
  if (sizes.length === 0) return null;
  if (!node) return key.startsWith('Arrow') ? { layer: 0, index: 0 } : null;
  const count = (c: number) => sizes[c] ?? 0;
  const clamp = (v: number, c: number) => Math.max(0, Math.min(count(c) - 1, v));
  const jump = (to: number) => {
    const from = count(node.layer);
    const t = from > 1 ? node.index / (from - 1) : 0;
    return { layer: to, index: clamp(Math.round(t * (count(to) - 1)), to) };
  };
  switch (key) {
    case 'ArrowUp':
      return { layer: node.layer, index: clamp(node.index - 1, node.layer) };
    case 'ArrowDown':
      return { layer: node.layer, index: clamp(node.index + 1, node.layer) };
    case 'ArrowLeft':
      return node.layer > 0 ? jump(node.layer - 1) : node;
    case 'ArrowRight':
      return node.layer < sizes.length - 1 ? jump(node.layer + 1) : node;
    default:
      return node;
  }
}

export interface EdgeRef {
  /** Node index in the source column. */
  from: number;
  /** Node index in the target column. */
  to: number;
  /** The weight (aggregated for grouped input rows). */
  weight: number;
  /** The edge value in the current mode (weight, gradient or contribution). */
  value: number;
}

export interface NodeInfo {
  layer: number;
  index: number;
  kind: 'input' | 'hidden' | 'output';
  label: string;
  /** Activation (L2 norm of x, y, z for a grouped input node), or null when unknown. */
  value: number | null;
  /** Bias of the unit; null for input nodes. */
  bias: number | null;
  /** Strongest incoming edges by |value|, largest first. */
  incoming: EdgeRef[];
  /** Strongest outgoing edges by |value|, largest first. */
  outgoing: EdgeRef[];
}

export function nodeLabel(data: NetworkData, layer: number, index: number, grouped: boolean): string {
  const last = data.layers.length;
  if (layer === 0)
    return grouped ? `landmark ${index}` : `landmark ${Math.floor(index / 3)} ${AXES[index % 3]}`;
  if (layer === last) return data.outputLabels?.[index] ?? `class ${index}`;
  return `hidden ${layer} unit ${index}`;
}

/**
 * Details for a hovered node. `weights` and `values` are the drawn per-layer edge values
 * in weights mode and in the current mode (they may be the same arrays).
 */
export function nodeInfo(
  data: NetworkData,
  weights: readonly Float32Array[],
  values: readonly Float32Array[],
  sizes: readonly number[],
  node: NodeRef,
  grouped: boolean,
  top = 5,
): NodeInfo {
  const { layer, index } = node;
  const last = sizes.length - 1;
  const act = columnActivations(data, layer, grouped);
  const pick = (refs: EdgeRef[]) =>
    refs
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value) || a.from - b.from || a.to - b.to)
      .slice(0, top);

  const incoming: EdgeRef[] = [];
  if (layer > 0) {
    const w = weights[layer - 1];
    const v = values[layer - 1];
    const ins = sizes[layer - 1] ?? 0;
    const outs = sizes[layer] ?? 0;
    for (let i = 0; i < ins; i++) {
      const k = i * outs + index;
      incoming.push({ from: i, to: index, weight: w?.[k] ?? 0, value: v?.[k] ?? 0 });
    }
  }
  const outgoing: EdgeRef[] = [];
  if (layer < last) {
    const w = weights[layer];
    const v = values[layer];
    const outs = sizes[layer + 1] ?? 0;
    for (let j = 0; j < outs; j++) {
      const k = index * outs + j;
      outgoing.push({ from: index, to: j, weight: w?.[k] ?? 0, value: v?.[k] ?? 0 });
    }
  }
  return {
    layer,
    index,
    kind: layer === 0 ? 'input' : layer === last ? 'output' : 'hidden',
    label: nodeLabel(data, layer, index, grouped),
    value: act ? (act[index] ?? null) : null,
    bias: layer > 0 ? (data.layers[layer - 1]?.b[index] ?? null) : null,
    incoming: pick(incoming),
    outgoing: pick(outgoing),
  };
}

export interface GraphSummary {
  /** e.g. "63 → 64 → 32 → 24" (feature counts, not the grouped view). */
  architecture: string;
  totalEdges: number;
  shownEdges: number;
  /** The strongest edges in the current mode, as text, largest first. */
  strongest: string[];
  /** Top output classes with their activation, when activations are known. */
  topOutputs: { label: string; value: number }[];
}

/** Text alternative for the graph. */
export function graphSummary(
  data: NetworkData,
  mode: GraphMode,
  grouped: boolean,
  topK: number,
  count = 5,
): GraphSummary {
  const sizes = columnSizes(data, grouped);
  const first = data.layers[0];
  const architecture = first ? [first.in, ...data.layers.map((l) => l.out)].join(' → ') : '';
  let totalEdges = 0;
  const all: { text: string; value: number }[] = [];
  data.layers.forEach((_, layer) => {
    const outs = sizes[layer + 1] ?? 0;
    const n = (sizes[layer] ?? 0) * outs;
    const values = layerEdgeValues(data, layer, mode, grouped).subarray(0, n);
    totalEdges += n;
    for (const k of topKIndices(values, count)) {
      const from = nodeLabel(data, layer, Math.floor(k / outs), grouped);
      const to = nodeLabel(data, layer + 1, k % outs, grouped);
      const value = values[k] ?? 0;
      all.push({ text: `${from} to ${to}: ${value.toPrecision(3)}`, value });
    }
  });
  all.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const out = data.activations?.[data.layers.length];
  const topOutputs = out
    ? Array.from(out, (value, i) => ({ label: nodeLabel(data, data.layers.length, i, grouped), value }))
        .sort((a, b) => b.value - a.value)
        .slice(0, 3)
    : [];
  return {
    architecture,
    totalEdges,
    shownEdges: Math.min(totalEdges, Math.max(0, Math.floor(topK))),
    strongest: all.slice(0, count).map((e) => e.text),
    topOutputs,
  };
}
