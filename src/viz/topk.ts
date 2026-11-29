/**
 * Partial selection of the k largest-magnitude values, plus the bucketing used to batch
 * edge strokes. Pure and allocation-free after construction, so the network graph can
 * call them every frame.
 */

/** Selects the indices of the k values with the largest |value| (unordered). */
export class TopKSelector {
  private idx = new Uint32Array(0);
  private mag = new Float32Array(0);

  /**
   * Returns a view (valid until the next call) of the indices of the `k` largest |values|,
   * in no particular order. Average O(n) (quickselect with median-of-three pivots). NaN counts as 0.
   */
  select(values: ArrayLike<number>, k: number, count = values.length): Uint32Array {
    const n = Math.min(count, values.length);
    const kk = Math.max(0, Math.min(n, Math.floor(k)));
    if (this.idx.length < n) {
      this.idx = new Uint32Array(n);
      this.mag = new Float32Array(n);
    }
    const idx = this.idx;
    const mag = this.mag;
    for (let i = 0; i < n; i++) {
      idx[i] = i;
      const v = Math.abs(values[i] ?? 0);
      mag[i] = v === v ? v : 0;
    }
    if (kk > 0 && kk < n) quickselect(idx, mag, 0, n - 1, kk - 1);
    return idx.subarray(0, kk);
  }
}

/** Rearranges idx[lo..hi] so the positions before and at `kth` hold the largest magnitudes (descending partition). */
function quickselect(idx: Uint32Array, mag: Float32Array, lo: number, hi: number, kth: number): void {
  while (hi > lo) {
    const mid = (lo + hi) >>> 1;
    // Median of three as the pivot, moved to `hi`.
    const a = mag[idx[lo] as number] as number;
    const b = mag[idx[mid] as number] as number;
    const c = mag[idx[hi] as number] as number;
    const m = a >= b === a <= c ? lo : b >= a === b <= c ? mid : hi;
    swap(idx, m, hi);
    const pivot = mag[idx[hi] as number] as number;
    let store = lo;
    for (let i = lo; i < hi; i++) {
      if ((mag[idx[i] as number] as number) > pivot) swap(idx, i, store++);
    }
    // Elements equal to the pivot go right after the strictly larger ones.
    let eq = store;
    for (let i = store; i < hi; i++) {
      if ((mag[idx[i] as number] as number) === pivot) swap(idx, i, eq++);
    }
    swap(idx, eq, hi);
    // Now [lo, store) > pivot, [store, eq] == pivot.
    if (kth < store) hi = store - 1;
    else if (kth > eq) lo = eq + 1;
    else return;
  }
}

function swap(a: Uint32Array, i: number, j: number): void {
  const t = a[i] as number;
  a[i] = a[j] as number;
  a[j] = t;
}

/** Convenience wrapper: a fresh array of the k largest-|value| indices, largest first. */
export function topKIndices(values: ArrayLike<number>, k: number): number[] {
  const sel = Array.from(new TopKSelector().select(values, k));
  return sel.sort((i, j) => Math.abs(values[j] ?? 0) - Math.abs(values[i] ?? 0) || i - j);
}

/**
 * Splits a budget of `k` edges across layers in proportion to their edge counts
 * (largest remainder), so every layer stays visible whatever its weight scale.
 */
export function allocateQuota(counts: readonly number[], k: number): number[] {
  const total = counts.reduce((a, b) => a + Math.max(0, b), 0);
  const budget = Math.max(0, Math.min(total, Math.floor(k)));
  if (total === 0) return counts.map(() => 0);
  const exact = counts.map((c) => (Math.max(0, c) * budget) / total);
  const out = exact.map(Math.floor);
  let left = budget - out.reduce((a, b) => a + b, 0);
  const order = exact.map((e, i) => ({ i, r: e - Math.floor(e) })).sort((a, b) => b.r - a.r || a.i - b.i);
  for (const { i } of order) {
    if (left <= 0) break;
    if ((out[i] ?? 0) < (counts[i] ?? 0)) {
      out[i] = (out[i] ?? 0) + 1;
      left--;
    }
  }
  return out;
}

/**
 * Counting sort of `items` by `keys` (each in [0, buckets)). After the call,
 * `order[offsets[b] .. offsets[b + 1])` holds the items of bucket b, in input order.
 */
export function bucketize(
  items: ArrayLike<number>,
  keys: ArrayLike<number>,
  count: number,
  buckets: number,
  order: Uint32Array,
  offsets: Uint32Array,
): void {
  offsets.fill(0, 0, buckets + 1);
  for (let i = 0; i < count; i++) {
    const k = keys[i] as number;
    offsets[k + 1] = (offsets[k + 1] as number) + 1;
  }
  for (let b = 0; b < buckets; b++) offsets[b + 1] = (offsets[b + 1] as number) + (offsets[b] as number);
  const cursor = offsets.slice(0, buckets);
  for (let i = 0; i < count; i++) {
    const k = keys[i] as number;
    order[cursor[k] as number] = items[i] as number;
    cursor[k] = (cursor[k] as number) + 1;
  }
}

/** Quantizes |value| / max into `levels` width buckets (0 .. levels - 1). */
export function widthLevel(value: number, max: number, levels: number): number {
  if (!(max > 0)) return 0;
  const t = Math.abs(value) / max;
  if (!(t > 0)) return 0;
  return Math.min(levels - 1, Math.floor(t * levels));
}
