/**
 * Finite-difference gradient checking, used by the engine tests.
 * Perturbations are applied to the float32 parameters in place; the loss is read back as a double.
 */

/** Central differences of `loss()` with respect to each entry of `x`, accumulated in float64. */
export function numericGradient(loss: () => number, x: Float32Array, eps = 1e-3): Float64Array {
  const grad = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const orig = x[i] as number;
    x[i] = orig + eps;
    const up = x[i] as number; // the float32 value actually used
    const lPlus = loss();
    x[i] = orig - eps;
    const down = x[i] as number;
    const lMinus = loss();
    x[i] = orig;
    grad[i] = (lPlus - lMinus) / (up - down);
  }
  return grad;
}

/** Relative error ‖a − b‖ / (‖a‖ + ‖b‖), in float64. Zero when both are zero. */
export function relativeError(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error('relativeError: length mismatch');
  let diff = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] as number;
    const y = b[i] as number;
    diff += (x - y) * (x - y);
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) + Math.sqrt(nb);
  return denom === 0 ? 0 : Math.sqrt(diff) / denom;
}
