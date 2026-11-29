import { columnSizes, layerEdgeValues, type GraphMode, type NetworkData, type NodeRef } from './network';
import { allocateQuota, bucketize, TopKSelector, widthLevel } from './topk';

/** Stroke width levels. Width = 0.5 + level * 0.5 px, so 0.5 to 3 px. */
export const WIDTH_LEVELS = 6;
/** Edge states, drawn in the order dim, normal, highlight. */
export const EDGE_NORMAL = 0;
export const EDGE_DIM = 1;
export const EDGE_HIGHLIGHT = 2;
/** key = state * 2 * WIDTH_LEVELS + negative * WIDTH_LEVELS + level */
export const EDGE_BUCKETS = 3 * 2 * WIDTH_LEVELS;

export function bucketKey(state: number, negative: boolean, level: number): number {
  return state * 2 * WIDTH_LEVELS + (negative ? WIDTH_LEVELS : 0) + level;
}

/**
 * The edge half of the network graph, without any drawing: per-mode edge values, the
 * top-k selection (budget split across layers by edge count, then the largest |value|
 * within each layer) and the batching of edges into a few stroke buckets by state, sign
 * and width. Buffers are reused, so a live frame allocates nothing once sizes are stable.
 */
export class EdgeScene {
  sizes: number[] = [];
  /** Drawn edge values per layer (length >= sizes[l] * sizes[l + 1]). */
  values: Float32Array[] = [];
  /** max |value| per layer, the reference for edge width. */
  layerMax: number[] = [];
  /** Global id of the first edge of each layer; global id = offset + i * out + j. */
  edgeOffsets: number[] = [];
  totalEdges = 0;
  /** Bucketed global edge ids: bucket b is `order[offsets[b] .. offsets[b + 1])`. */
  order = new Uint32Array(0);
  offsets = new Uint32Array(EDGE_BUCKETS + 1);
  /** Number of selected (top-k) edges. */
  selectedCount = 0;

  private selected = new Uint32Array(0);
  private items = new Uint32Array(0);
  private keys = new Uint8Array(0);
  private readonly selector = new TopKSelector();

  /** Recomputes edge values and the top-k selection. */
  update(data: NetworkData, mode: GraphMode, grouped: boolean, topK: number): void {
    const sizes = columnSizes(data, grouped);
    this.sizes = sizes;
    const counts = data.layers.map((_, l) => (sizes[l] ?? 0) * (sizes[l + 1] ?? 0));
    this.edgeOffsets = [];
    let total = 0;
    for (const c of counts) {
      this.edgeOffsets.push(total);
      total += c;
    }
    this.totalEdges = total;
    if (this.selected.length < total) {
      this.selected = new Uint32Array(total);
      this.items = new Uint32Array(total);
      this.keys = new Uint8Array(total);
      this.order = new Uint32Array(total);
    }

    const quota = allocateQuota(counts, topK);
    let n = 0;
    this.layerMax = [];
    for (let l = 0; l < data.layers.length; l++) {
      const v = layerEdgeValues(data, l, mode, grouped, this.values[l]);
      this.values[l] = v;
      const count = counts[l] ?? 0;
      let max = 0;
      for (let k = 0; k < count; k++) {
        const a = Math.abs(v[k] ?? 0);
        if (a > max) max = a;
      }
      this.layerMax.push(max);
      const picked = this.selector.select(v, quota[l] ?? 0, count);
      const offset = this.edgeOffsets[l] ?? 0;
      for (let k = 0; k < picked.length; k++) this.selected[n++] = offset + (picked[k] ?? 0);
    }
    this.values.length = data.layers.length;
    this.selectedCount = n;
  }

  /** Layer of a global edge id. */
  layerOf(id: number): number {
    let l = this.edgeOffsets.length - 1;
    while (l > 0 && (this.edgeOffsets[l] ?? 0) > id) l--;
    return l;
  }

  /** Value of a global edge id. */
  valueOf(id: number): number {
    const l = this.layerOf(id);
    return this.values[l]?.[id - (this.edgeOffsets[l] ?? 0)] ?? 0;
  }

  /**
   * Fills the buckets. Without a hovered node all selected edges are normal. With one,
   * every edge touching it is highlighted (even outside the top-k) and the rest dim.
   */
  buildBuckets(hover: NodeRef | null): void {
    const { sizes, edgeOffsets, items, keys } = this;
    let n = 0;
    const push = (id: number, state: number) => {
      const l = this.layerOf(id);
      const v = this.values[l]?.[id - (edgeOffsets[l] ?? 0)] ?? 0;
      items[n] = id;
      keys[n] = bucketKey(state, v < 0, widthLevel(v, this.layerMax[l] ?? 0, WIDTH_LEVELS));
      n++;
    };
    const touches = (id: number) => {
      if (!hover) return false;
      const l = this.layerOf(id);
      const outs = sizes[l + 1] ?? 1;
      const local = id - (edgeOffsets[l] ?? 0);
      return (
        (l === hover.layer - 1 && local % outs === hover.index) ||
        (l === hover.layer && Math.floor(local / outs) === hover.index)
      );
    };

    for (let s = 0; s < this.selectedCount; s++) {
      const id = this.selected[s] ?? 0;
      if (hover && touches(id)) continue;
      push(id, hover ? EDGE_DIM : EDGE_NORMAL);
    }
    if (hover) {
      const inL = hover.layer - 1;
      if (inL >= 0 && inL < edgeOffsets.length) {
        const ins = sizes[inL] ?? 0;
        const outs = sizes[hover.layer] ?? 0;
        for (let i = 0; i < ins; i++) push((edgeOffsets[inL] ?? 0) + i * outs + hover.index, EDGE_HIGHLIGHT);
      }
      if (hover.layer < edgeOffsets.length) {
        const outs = sizes[hover.layer + 1] ?? 0;
        for (let j = 0; j < outs; j++) {
          push((edgeOffsets[hover.layer] ?? 0) + hover.index * outs + j, EDGE_HIGHLIGHT);
        }
      }
    }
    bucketize(items, keys, n, EDGE_BUCKETS, this.order, this.offsets);
  }

  /** Selected edge ids of one layer, strongest first, at most `max` (for the signal pulse). */
  strongestInLayer(layer: number, max: number): number[] {
    const from = this.edgeOffsets[layer] ?? 0;
    const to = layer + 1 < this.edgeOffsets.length ? (this.edgeOffsets[layer + 1] ?? 0) : this.totalEdges;
    const ids: number[] = [];
    for (let s = 0; s < this.selectedCount; s++) {
      const id = this.selected[s] ?? 0;
      if (id >= from && id < to) ids.push(id);
    }
    return ids.sort((a, b) => Math.abs(this.valueOf(b)) - Math.abs(this.valueOf(a))).slice(0, max);
  }
}
