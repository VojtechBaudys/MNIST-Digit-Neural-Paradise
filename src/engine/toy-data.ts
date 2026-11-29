/**
 * Small synthetic datasets for tests, benchmarks and demos.
 */
import { Rng } from './rng';
import { type Mat, zeros } from './tensor';

export interface LabeledData {
  /** One sample per row. */
  X: Mat;
  /** Class index per row. */
  y: Int32Array;
}

/** The four XOR points with labels 0/1. */
export function makeXor(): LabeledData {
  const X = zeros(4, 2);
  X.data.set([0, 0, 0, 1, 1, 0, 1, 1]);
  return { X, y: Int32Array.from([0, 1, 1, 0]) };
}

/**
 * Interleaved 2D spirals (the classic CS231n toy problem): `classes` arms of `pointsPerClass`
 * points each, with gaussian angle noise of `noise` radians.
 */
export function makeSpiral(pointsPerClass = 100, classes = 3, seed = 0, noise = 0.2): LabeledData {
  const rng = new Rng(seed);
  const n = pointsPerClass * classes;
  const X = zeros(n, 2);
  const y = new Int32Array(n);
  for (let c = 0; c < classes; c++) {
    for (let i = 0; i < pointsPerClass; i++) {
      const k = c * pointsPerClass + i;
      const frac = pointsPerClass > 1 ? i / (pointsPerClass - 1) : 0;
      const r = frac;
      const t = c * 4 + frac * 4 + rng.gaussian(0, noise);
      X.data[2 * k] = r * Math.sin(t);
      X.data[2 * k + 1] = r * Math.cos(t);
      y[k] = c;
    }
  }
  return { X, y };
}
