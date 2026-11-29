/**
 * Classification and training-health metrics for the dashboard.
 */
import type { Sequential } from './model';
import type { Mat } from './tensor';
import { argmaxRow } from './tensor';

/** Fraction of positions where `pred` equals `truth`. NaN for empty input. */
export function accuracy(pred: ArrayLike<number>, truth: ArrayLike<number>): number {
  if (pred.length !== truth.length) throw new Error('accuracy: length mismatch');
  if (pred.length === 0) return NaN;
  let correct = 0;
  for (let i = 0; i < pred.length; i++) if (pred[i] === truth[i]) correct++;
  return correct / pred.length;
}

/** Argmax of every row (e.g. of probabilities or logits). */
export function argmaxRows(m: Mat, out?: Int32Array): Int32Array {
  const o = out ?? new Int32Array(m.rows);
  for (let r = 0; r < m.rows; r++) o[r] = argmaxRow(m, r);
  return o;
}

export interface ConfusionMatrix {
  numClasses: number;
  /** Row-major counts: `counts[t * numClasses + p]` = samples of true class t predicted as p. */
  counts: Uint32Array;
}

export function confusionMatrix(
  truth: ArrayLike<number>,
  pred: ArrayLike<number>,
  numClasses: number,
): ConfusionMatrix {
  if (pred.length !== truth.length) throw new Error('confusionMatrix: length mismatch');
  const counts = new Uint32Array(numClasses * numClasses);
  for (let i = 0; i < truth.length; i++) {
    const t = truth[i] as number;
    const p = pred[i] as number;
    if (t < 0 || t >= numClasses || p < 0 || p >= numClasses) {
      throw new Error(`confusionMatrix: class out of range at ${i}`);
    }
    const k = t * numClasses + p;
    counts[k] = (counts[k] as number) + 1;
  }
  return { numClasses, counts };
}

export interface PerClassMetrics {
  /** TP / (TP + FP); 0 when the class was never predicted. */
  precision: Float32Array;
  /** TP / (TP + FN); 0 when the class has no samples (check `support`). */
  recall: Float32Array;
  /** Number of true samples per class. */
  support: Uint32Array;
}

export function perClassMetrics(cm: ConfusionMatrix): PerClassMetrics {
  const k = cm.numClasses;
  const precision = new Float32Array(k);
  const recall = new Float32Array(k);
  const support = new Uint32Array(k);
  for (let c = 0; c < k; c++) {
    const tp = cm.counts[c * k + c] as number;
    let rowSum = 0;
    let colSum = 0;
    for (let j = 0; j < k; j++) {
      rowSum += cm.counts[c * k + j] as number;
      colSum += cm.counts[j * k + c] as number;
    }
    support[c] = rowSum;
    precision[c] = colSum > 0 ? tp / colSum : 0;
    recall[c] = rowSum > 0 ? tp / rowSum : 0;
  }
  return { precision, recall, support };
}

export interface Histogram {
  /** Lower edge of the first bin. */
  min: number;
  /** Upper edge of the last bin. */
  max: number;
  counts: Uint32Array;
}

/**
 * Equal-width histogram. The range defaults to the data's min/max; values outside a given range are
 * clamped into the end bins. Non-finite values are ignored.
 */
export function histogram(values: ArrayLike<number>, bins = 20, range?: [number, number]): Histogram {
  if (!(bins >= 1 && Number.isInteger(bins))) throw new Error('histogram: bins must be a positive integer');
  let min = range ? range[0] : Infinity;
  let max = range ? range[1] : -Infinity;
  if (!range) {
    for (let i = 0; i < values.length; i++) {
      const v = values[i] as number;
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    if (min === Infinity) {
      min = 0;
      max = 0;
    }
  }
  const counts = new Uint32Array(bins);
  const width = max - min;
  for (let i = 0; i < values.length; i++) {
    const v = values[i] as number;
    if (!Number.isFinite(v)) continue;
    let b = width > 0 ? Math.floor(((v - min) / width) * bins) : 0;
    if (b < 0) b = 0;
    if (b >= bins) b = bins - 1;
    counts[b] = (counts[b] as number) + 1;
  }
  return { min, max, counts };
}

/** One weight histogram per layer (over `W`, excluding biases). */
export function weightHistograms(model: Sequential, bins = 20): Histogram[] {
  return model.layers.map((l) => histogram(l.W.data, bins));
}

/** Euclidean norm, accumulated in float64. */
export function l2Norm(values: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i] as number;
    s += v * v;
  }
  return Math.sqrt(s);
}

/** Per-layer gradient L2 norm `sqrt(‖dW‖² + ‖db‖²)` from the last backward pass. */
export function gradientNorms(model: Sequential): number[] {
  return model.layers.map((l) => Math.hypot(l2Norm(l.dW.data), l2Norm(l.db)));
}
