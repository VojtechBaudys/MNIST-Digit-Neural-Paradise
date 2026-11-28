/**
 * Elementwise activation functions with their derivatives.
 *
 * `backward` computes `dL/dz = dL/da ⊙ f'(z)`. It receives both the pre-activation `z` and the
 * activation `a = f(z)` because some derivatives are cheapest in terms of `a` (tanh, sigmoid).
 * Output layers use `linear`: softmax is fused into the loss (see losses.ts).
 */

export type ActivationName = 'linear' | 'relu' | 'leakyRelu' | 'tanh' | 'sigmoid';

export const ACTIVATION_NAMES: readonly ActivationName[] = ['linear', 'relu', 'leakyRelu', 'tanh', 'sigmoid'];

/** Negative-side slope of leakyRelu. */
export const LEAKY_SLOPE = 0.01;

export interface Activation {
  readonly name: ActivationName;
  /** Scalar f(z). */
  f(z: number): number;
  /** Scalar f'(z), given z and a = f(z). */
  df(z: number, a: number): number;
  /** `out[i] = f(z[i])`. `out` may alias `z`. */
  forward(z: Float32Array, out: Float32Array): void;
  /** `dLdz[i] = dLda[i] · f'(z[i])`. `dLdz` may alias `dLda`. */
  backward(z: Float32Array, a: Float32Array, dLda: Float32Array, dLdz: Float32Array): void;
}

const sigmoidScalar = (z: number): number => {
  // Branch keeps exp() from overflowing for large |z|.
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
};

const linear: Activation = {
  name: 'linear',
  f: (z) => z,
  df: () => 1,
  forward(z, out) {
    if (out !== z) out.set(z);
  },
  backward(_z, _a, dLda, dLdz) {
    if (dLdz !== dLda) dLdz.set(dLda);
  },
};

const relu: Activation = {
  name: 'relu',
  f: (z) => (z > 0 ? z : 0),
  df: (z) => (z > 0 ? 1 : 0),
  forward(z, out) {
    for (let i = 0; i < z.length; i++) {
      const v = z[i] as number;
      out[i] = v > 0 ? v : 0;
    }
  },
  backward(z, _a, dLda, dLdz) {
    for (let i = 0; i < z.length; i++) dLdz[i] = (z[i] as number) > 0 ? (dLda[i] as number) : 0;
  },
};

const leakyRelu: Activation = {
  name: 'leakyRelu',
  f: (z) => (z > 0 ? z : LEAKY_SLOPE * z),
  df: (z) => (z > 0 ? 1 : LEAKY_SLOPE),
  forward(z, out) {
    for (let i = 0; i < z.length; i++) {
      const v = z[i] as number;
      out[i] = v > 0 ? v : LEAKY_SLOPE * v;
    }
  },
  backward(z, _a, dLda, dLdz) {
    for (let i = 0; i < z.length; i++) {
      const g = dLda[i] as number;
      dLdz[i] = (z[i] as number) > 0 ? g : LEAKY_SLOPE * g;
    }
  },
};

const tanh: Activation = {
  name: 'tanh',
  f: (z) => Math.tanh(z),
  df: (_z, a) => 1 - a * a,
  forward(z, out) {
    for (let i = 0; i < z.length; i++) out[i] = Math.tanh(z[i] as number);
  },
  backward(_z, a, dLda, dLdz) {
    for (let i = 0; i < a.length; i++) {
      const v = a[i] as number;
      dLdz[i] = (dLda[i] as number) * (1 - v * v);
    }
  },
};

const sigmoid: Activation = {
  name: 'sigmoid',
  f: sigmoidScalar,
  df: (_z, a) => a * (1 - a),
  forward(z, out) {
    for (let i = 0; i < z.length; i++) out[i] = sigmoidScalar(z[i] as number);
  },
  backward(_z, a, dLda, dLdz) {
    for (let i = 0; i < a.length; i++) {
      const v = a[i] as number;
      dLdz[i] = (dLda[i] as number) * v * (1 - v);
    }
  },
};

const REGISTRY: Record<ActivationName, Activation> = { linear, relu, leakyRelu, tanh, sigmoid };

export function getActivation(name: ActivationName): Activation {
  return REGISTRY[name];
}

export function isActivationName(v: unknown): v is ActivationName {
  return typeof v === 'string' && (ACTIVATION_NAMES as readonly string[]).includes(v);
}
