/** Binned counts, e.g. a layer's weight distribution. `edges.length === counts.length + 1`. */
export interface HistogramData {
  edges: ArrayLike<number>;
  counts: ArrayLike<number>;
}

export interface HistogramResult extends HistogramData {
  edges: Float64Array;
  counts: Uint32Array;
  /** Number of finite values counted. */
  total: number;
  mean: number;
  std: number;
}

/**
 * Bins the finite values into `bins` equal-width bins over `range` (default: the data
 * extent). Values outside `range` are clamped into the first or last bin; the last bin
 * includes its upper edge.
 */
export function histogram(
  values: ArrayLike<number>,
  bins: number,
  range?: readonly [number, number],
): HistogramResult {
  const nb = Math.max(1, Math.floor(bins));
  let lo = Infinity;
  let hi = -Infinity;
  let sum = 0;
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i] ?? Number.NaN;
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
    sum += v;
    total++;
  }
  const mean = total > 0 ? sum / total : 0;
  let sq = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i] ?? Number.NaN;
    if (Number.isFinite(v)) sq += (v - mean) ** 2;
  }
  if (range) [lo, hi] = [Math.min(range[0], range[1]), Math.max(range[0], range[1])];
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) [lo, hi] = [0, 1];
  if (lo === hi) [lo, hi] = [lo - 0.5, hi + 0.5];

  const edges = new Float64Array(nb + 1);
  const width = (hi - lo) / nb;
  for (let b = 0; b <= nb; b++) edges[b] = lo + b * width;
  edges[nb] = hi;

  const counts = new Uint32Array(nb);
  for (let i = 0; i < values.length; i++) {
    const v = values[i] ?? Number.NaN;
    if (!Number.isFinite(v)) continue;
    const b = Math.min(nb - 1, Math.max(0, Math.floor((v - lo) / width)));
    counts[b] = (counts[b] ?? 0) + 1;
  }
  return { edges, counts, total, mean, std: total > 0 ? Math.sqrt(sq / total) : 0 };
}

/** A range centred on zero that covers all finite values, so +/- weights stay balanced. */
export function symmetricRange(values: ArrayLike<number>): [number, number] {
  let m = 0;
  for (let i = 0; i < values.length; i++) {
    const v = Math.abs(values[i] ?? 0);
    if (Number.isFinite(v) && v > m) m = v;
  }
  return m > 0 ? [-m, m] : [-1, 1];
}
