/**
 * Fully connected layer: `z = x · W + b`, `a = f(z)`, optionally followed by inverted dropout.
 *
 * Shapes (batch size B):
 * - `x`: B x inputs, `W`: inputs x units (row-major, so `W[i * units + j]` is the edge input i → unit j),
 *   `b`: units, `z`, `a`, `out`: B x units.
 *
 * Buffers are preallocated per batch size and reused, so a training loop with a fixed batch size
 * (plus one smaller trailing batch) allocates nothing after its first epoch. The cached `x`, `z`,
 * `a`, `out` and `dLdz` stay valid until the next `forward` with the same batch size.
 */
import { type Activation, type ActivationName, getActivation } from './activations';
import type { Rng } from './rng';
import { type Mat, addRowVec, colSum, matmul, zeros } from './tensor';

export type InitName = 'he' | 'xavier';

export interface DenseOptions {
  /** Weight init. Defaults to He for relu-like activations and Xavier otherwise. */
  init?: InitName;
  /** Dropout rate in [0, 1) applied to this layer's output during training. Default 0. */
  dropout?: number;
  /** When given, weights are initialised immediately. */
  rng?: Rng;
}

interface DenseBuffers {
  z: Mat;
  a: Mat;
  /** Output after dropout; the same object as `a` when the layer has no dropout. */
  out: Mat;
  mask: Float32Array | null;
  dLdz: Mat;
  dLdx: Mat;
}

export function defaultInit(activation: ActivationName): InitName {
  return activation === 'relu' || activation === 'leakyRelu' ? 'he' : 'xavier';
}

export class Dense {
  readonly inputs: number;
  readonly units: number;
  readonly activation: Activation;
  readonly init: InitName;
  readonly dropout: number;

  /** Weights, inputs x units. */
  readonly W: Mat;
  /** Biases, one per unit. */
  readonly b: Float32Array;
  /** Gradient of the loss w.r.t. `W`, filled by `backward`. */
  readonly dW: Mat;
  /** Gradient of the loss w.r.t. `b`, filled by `backward`. */
  readonly db: Float32Array;

  /** Frozen layers still compute gradients (for display) but optimizers do not update them. */
  frozen = false;

  /** Input of the last forward pass (a reference, not a copy). */
  x: Mat | null = null;
  /** Pre-activation of the last forward pass. */
  z: Mat | null = null;
  /** Activation of the last forward pass, before dropout. */
  a: Mat | null = null;
  /** What the next layer received: `a` after dropout (or `a` itself). */
  out: Mat | null = null;
  /** dL/dz from the last backward pass. */
  dLdz: Mat | null = null;
  /** dL/d(out) received by the last backward pass (a reference to the caller's matrix). */
  dLdOut: Mat | null = null;

  private readonly buffers = new Map<number, DenseBuffers>();
  private current: DenseBuffers | null = null;
  private lastTraining = false;

  constructor(
    inputs: number,
    units: number,
    activation: ActivationName = 'relu',
    options: DenseOptions = {},
  ) {
    if (!(inputs > 0 && units > 0 && Number.isInteger(inputs) && Number.isInteger(units))) {
      throw new Error(`Dense: invalid shape ${inputs} -> ${units}`);
    }
    const dropout = options.dropout ?? 0;
    if (!(dropout >= 0 && dropout < 1)) throw new Error(`Dense: dropout ${dropout} not in [0, 1)`);
    this.inputs = inputs;
    this.units = units;
    this.activation = getActivation(activation);
    this.init = options.init ?? defaultInit(activation);
    this.dropout = dropout;
    this.W = zeros(inputs, units);
    this.b = new Float32Array(units);
    this.dW = zeros(inputs, units);
    this.db = new Float32Array(units);
    if (options.rng) this.initialize(options.rng);
  }

  get paramCount(): number {
    return this.inputs * this.units + this.units;
  }

  /** He: N(0, 2/inputs). Xavier (Glorot normal): N(0, 2/(inputs + units)). Biases start at zero. */
  initialize(rng: Rng): void {
    const variance = this.init === 'he' ? 2 / this.inputs : 2 / (this.inputs + this.units);
    const std = Math.sqrt(variance);
    const w = this.W.data;
    for (let i = 0; i < w.length; i++) w[i] = rng.gaussian(0, std);
    this.b.fill(0);
  }

  private buffersFor(rows: number): DenseBuffers {
    let buf = this.buffers.get(rows);
    if (!buf) {
      const a = zeros(rows, this.units);
      buf = {
        z: zeros(rows, this.units),
        a,
        out: this.dropout > 0 ? zeros(rows, this.units) : a,
        mask: this.dropout > 0 ? new Float32Array(rows * this.units) : null,
        dLdz: zeros(rows, this.units),
        dLdx: zeros(rows, this.inputs),
      };
      this.buffers.set(rows, buf);
    }
    return buf;
  }

  /**
   * Forward pass. Returns the layer output (an internal buffer, valid until the next forward with
   * the same batch size). Dropout is active only when `training` is true and an `rng` is given.
   */
  forward(x: Mat, training = false, rng?: Rng): Mat {
    if (x.cols !== this.inputs)
      throw new Error(`Dense.forward: got ${x.cols} inputs, expected ${this.inputs}`);
    const buf = this.buffersFor(x.rows);
    this.current = buf;
    matmul(x, this.W, buf.z);
    addRowVec(buf.z, this.b, buf.z);
    this.activation.forward(buf.z.data, buf.a.data);
    const useDropout = training && this.dropout > 0 && rng !== undefined;
    this.lastTraining = useDropout;
    if (buf.mask) {
      const mask = buf.mask;
      const a = buf.a.data;
      const o = buf.out.data;
      if (useDropout && rng) {
        const keep = 1 - this.dropout;
        const scaleKept = 1 / keep;
        for (let i = 0; i < mask.length; i++) {
          const m = rng.next() < keep ? scaleKept : 0;
          mask[i] = m;
          o[i] = (a[i] as number) * m;
        }
      } else {
        o.set(a);
      }
    }
    this.x = x;
    this.z = buf.z;
    this.a = buf.a;
    this.out = buf.out;
    return buf.out;
  }

  /**
   * Backward pass given dL/d(out). Fills `dW`, `db` and `dLdz`, and returns dL/dx
   * (or null when `needInputGrad` is false, e.g. for the first layer).
   * `dLdOut` may be any matrix of the right shape; it is not modified.
   */
  backward(dLdOut: Mat, needInputGrad = true): Mat | null {
    const buf = this.current;
    const x = this.x;
    if (!buf || !x) throw new Error('Dense.backward called before forward');
    if (dLdOut.rows !== buf.z.rows || dLdOut.cols !== this.units) {
      throw new Error('Dense.backward: gradient shape mismatch');
    }
    const dz = buf.dLdz;
    if (buf.mask && this.lastTraining) {
      const m = buf.mask;
      const g = dLdOut.data;
      for (let i = 0; i < m.length; i++) dz.data[i] = (g[i] as number) * (m[i] as number);
      this.activation.backward(buf.z.data, buf.a.data, dz.data, dz.data);
    } else {
      this.activation.backward(buf.z.data, buf.a.data, dLdOut.data, dz.data);
    }
    matmul(x, dz, this.dW, true, false);
    colSum(dz, this.db);
    this.dLdz = dz;
    this.dLdOut = dLdOut;
    if (!needInputGrad) return null;
    matmul(dz, this.W, buf.dLdx, false, true);
    return buf.dLdx;
  }
}
