/**
 * Fused, numerically stable softmax + cross-entropy.
 *
 * Conventions:
 * - `logits` is a `batch x classes` matrix (the output of a `linear` last layer).
 * - Labels are class indices.
 * - The returned loss is the **mean** over the batch of `−log p(true class)`.
 * - `dLdz` is the gradient of that mean loss with respect to the logits:
 *   `dL/dz = (p − y) / batch`, with `y` the one-hot label. For a single sample this is exactly `p − y`.
 * - L2 weight decay is applied by the optimizer and is not part of this loss value.
 */
import type { Mat } from './tensor';

/** Row-wise softmax, subtracting each row's max first so exp() never overflows. `out` may alias `logits`. */
export function softmaxRows(logits: Mat, out: Mat): Mat {
  if (out.rows !== logits.rows || out.cols !== logits.cols) throw new Error('softmaxRows: shape mismatch');
  const { rows, cols } = logits;
  const z = logits.data;
  const p = out.data;
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let max = -Infinity;
    for (let c = 0; c < cols; c++) {
      const v = z[base + c] as number;
      if (v > max) max = v;
    }
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      const e = Math.exp((z[base + c] as number) - max);
      p[base + c] = e;
      sum += e;
    }
    const inv = 1 / sum;
    for (let c = 0; c < cols; c++) p[base + c] = (p[base + c] as number) * inv;
  }
  return out;
}

/**
 * Computes softmax probabilities into `probs`, optionally `dL/dz` into `dLdz`, and returns the mean loss.
 * The per-row loss uses log-sum-exp (`max + log Σ exp(z − max) − z_true`), so it stays finite for
 * logits of any magnitude. `probs` must not alias `logits`; `dLdz` may alias `probs`.
 */
export function softmaxCrossEntropy(
  logits: Mat,
  labels: ArrayLike<number>,
  probs: Mat,
  dLdz?: Mat | null,
): number {
  const { rows, cols } = logits;
  if (labels.length < rows) throw new Error(`softmaxCrossEntropy: ${labels.length} labels for ${rows} rows`);
  if (probs.rows !== rows || probs.cols !== cols)
    throw new Error('softmaxCrossEntropy: probs shape mismatch');
  if (probs.data === logits.data) throw new Error('softmaxCrossEntropy: probs aliases logits');
  if (dLdz && (dLdz.rows !== rows || dLdz.cols !== cols)) {
    throw new Error('softmaxCrossEntropy: dLdz shape mismatch');
  }
  const z = logits.data;
  const p = probs.data;
  let total = 0;
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    const y = labels[r] as number;
    if (!(y >= 0 && y < cols && Number.isInteger(y))) {
      throw new Error(`softmaxCrossEntropy: label ${y} out of range for ${cols} classes`);
    }
    let max = -Infinity;
    for (let c = 0; c < cols; c++) {
      const v = z[base + c] as number;
      if (v > max) max = v;
    }
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      const e = Math.exp((z[base + c] as number) - max);
      p[base + c] = e;
      sum += e;
    }
    const inv = 1 / sum;
    for (let c = 0; c < cols; c++) p[base + c] = (p[base + c] as number) * inv;
    total += max + Math.log(sum) - (z[base + y] as number);
  }
  if (dLdz) {
    const g = dLdz.data;
    const invB = 1 / rows;
    for (let r = 0; r < rows; r++) {
      const base = r * cols;
      const y = labels[r] as number;
      for (let c = 0; c < cols; c++) {
        const target = c === y ? 1 : 0;
        g[base + c] = ((p[base + c] as number) - target) * invB;
      }
    }
  }
  return rows === 0 ? 0 : total / rows;
}
