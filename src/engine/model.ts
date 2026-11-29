/**
 * Sequential stack of Dense layers ending in a `linear` layer that emits logits.
 * Softmax is applied by the fused loss during training and by `predict*` at inference time.
 */
import { type ActivationName } from './activations';
import { Dense, type InitName } from './layers';
import { softmaxRows } from './losses';
import { Rng, deriveSeed } from './rng';
import { type Mat, argmaxRow, mat, zeros } from './tensor';

export interface LayerSpec {
  units: number;
  activation: ActivationName;
  init?: InitName;
  dropout?: number;
}

export interface Arch {
  /** Number of input features (63 for 21 landmarks x 3). */
  inputs: number;
  /** Hidden layers followed by the output layer. The last layer should be `linear` (logits). */
  layers: LayerSpec[];
}

/** A trainable tensor with its gradient, as seen by the optimizers. */
export interface Param {
  /** e.g. `"dense0.W"`. */
  readonly name: string;
  readonly layer: number;
  readonly kind: 'W' | 'b';
  readonly value: Float32Array;
  readonly grad: Float32Array;
  /** Mirrors the owning layer's `frozen` flag. */
  readonly frozen: boolean;
  /** Whether L2 weight decay applies (weights yes, biases no). */
  readonly decay: boolean;
}

/** `63 → 64 relu → 32 relu → 24` logits (softmax in the loss). */
export function defaultArch(numClasses = 24, inputs = 63): Arch {
  return {
    inputs,
    layers: [
      { units: 64, activation: 'relu' },
      { units: 32, activation: 'relu' },
      { units: numClasses, activation: 'linear' },
    ],
  };
}

export const DEFAULT_ARCH: Arch = defaultArch();

/** Rows per chunk when running a whole dataset through the model. */
export const EVAL_CHUNK = 256;

/** Calls `fn` with consecutive row views of `X` of at most `chunk` rows (views share X's storage). */
export function forEachChunk(X: Mat, chunk: number, fn: (view: Mat, start: number) => void): void {
  for (let start = 0; start < X.rows; start += chunk) {
    const end = Math.min(X.rows, start + chunk);
    fn(mat(end - start, X.cols, X.data.subarray(start * X.cols, end * X.cols)), start);
  }
}

export class Sequential {
  readonly arch: Arch;
  readonly seed: number;
  readonly layers: Dense[];
  /** Drives dropout masks; seeded from `seed` so runs are reproducible. */
  readonly dropoutRng: Rng;

  private readonly paramList: Param[];
  private readonly single: Mat;
  private readonly singleProbs: Mat;
  private readonly probBuffers = new Map<number, Mat>();

  /** Builds the model and initialises its weights from `seed`. */
  constructor(arch: Arch, seed = 0) {
    if (arch.layers.length === 0) throw new Error('Sequential: arch has no layers');
    this.arch = copyArch(arch);
    this.seed = seed >>> 0;
    const initRng = new Rng(deriveSeed(this.seed, 0));
    this.dropoutRng = new Rng(deriveSeed(this.seed, 1));
    let inputs = arch.inputs;
    this.layers = arch.layers.map((spec) => {
      const layer = new Dense(inputs, spec.units, spec.activation, {
        ...(spec.init ? { init: spec.init } : {}),
        ...(spec.dropout ? { dropout: spec.dropout } : {}),
        rng: initRng,
      });
      inputs = spec.units;
      return layer;
    });
    this.paramList = this.layers.flatMap((layer, i) => [makeParam(layer, i, 'W'), makeParam(layer, i, 'b')]);
    this.single = zeros(1, arch.inputs);
    this.singleProbs = zeros(1, this.numClasses);
  }

  get inputs(): number {
    return this.arch.inputs;
  }

  get numClasses(): number {
    return (this.layers[this.layers.length - 1] as Dense).units;
  }

  get paramCount(): number {
    return this.layers.reduce((s, l) => s + l.paramCount, 0);
  }

  /** Runs all layers and returns the logits (an internal buffer). Dropout is active only when training. */
  forward(X: Mat, training = false): Mat {
    let h = X;
    for (const layer of this.layers) h = layer.forward(h, training, this.dropoutRng);
    return h;
  }

  /**
   * Backpropagates `dLdOut`, the gradient w.r.t. the model output (the logits, e.g. from
   * `softmaxCrossEntropy`), filling every layer's `dW`, `db` and `dLdz`. Call after `forward`.
   */
  backward(dLdOut: Mat): void {
    let g: Mat | null = dLdOut;
    for (let i = this.layers.length - 1; i >= 0 && g; i--) {
      g = (this.layers[i] as Dense).backward(g, i > 0);
    }
  }

  /** All parameters in a stable order: dense0.W, dense0.b, dense1.W, … */
  params(): Param[] {
    return this.paramList;
  }

  /** Class probabilities for one sample (`x` has `inputs` features). */
  predict(x: ArrayLike<number>, out?: Float32Array): Float32Array {
    if (x.length !== this.inputs)
      throw new Error(`predict: got ${x.length} features, expected ${this.inputs}`);
    this.single.data.set(x);
    softmaxRows(this.forward(this.single), this.singleProbs);
    const o = out ?? new Float32Array(this.numClasses);
    o.set(this.singleProbs.data);
    return o;
  }

  /** Class probabilities for every row of `X`. */
  predictProba(X: Mat, out?: Mat): Mat {
    const o = out ?? zeros(X.rows, this.numClasses);
    if (o.rows !== X.rows || o.cols !== this.numClasses) throw new Error('predictProba: out shape mismatch');
    forEachChunk(X, EVAL_CHUNK, (view, start) => {
      const probs = this.probBuffer(view.rows);
      softmaxRows(this.forward(view), probs);
      o.data.set(probs.data, start * this.numClasses);
    });
    return o;
  }

  /** Predicted class (argmax) for every row of `X`. */
  predictClasses(X: Mat, out?: Int32Array): Int32Array {
    const o = out ?? new Int32Array(X.rows);
    forEachChunk(X, EVAL_CHUNK, (view, start) => {
      const logits = this.forward(view);
      for (let r = 0; r < view.rows; r++) o[start + r] = argmaxRow(logits, r);
    });
    return o;
  }

  /** Reusable probability buffer for a given row count. */
  probBuffer(rows: number): Mat {
    let buf = this.probBuffers.get(rows);
    if (!buf) {
      buf = zeros(rows, this.numClasses);
      this.probBuffers.set(rows, buf);
    }
    return buf;
  }

  /** Freezes (or unfreezes) layer `index`; optimizers skip frozen layers. */
  freezeLayer(index: number, frozen = true): void {
    const layer = this.layers[index];
    if (!layer) throw new Error(`freezeLayer: no layer ${index}`);
    layer.frozen = frozen;
  }

  /** All weights flattened in `params()` order (W row-major, then b, per layer). */
  getWeights(out?: Float32Array): Float32Array {
    const o = out ?? new Float32Array(this.paramCount);
    if (o.length !== this.paramCount) throw new Error('getWeights: wrong length');
    let off = 0;
    for (const p of this.paramList) {
      o.set(p.value, off);
      off += p.value.length;
    }
    return o;
  }

  setWeights(flat: ArrayLike<number>): void {
    if (flat.length !== this.paramCount) {
      throw new Error(`setWeights: got ${flat.length} values, expected ${this.paramCount}`);
    }
    const src = flat instanceof Float32Array ? flat : Float32Array.from(flat);
    let off = 0;
    for (const p of this.paramList) {
      p.value.set(src.subarray(off, off + p.value.length));
      off += p.value.length;
    }
  }

  /** Independent copy with the same arch, seed, weights and frozen flags. */
  clone(): Sequential {
    const copy = new Sequential(this.arch, this.seed);
    copy.setWeights(this.getWeights());
    this.layers.forEach((l, i) => copy.freezeLayer(i, l.frozen));
    copy.dropoutRng.setState(this.dropoutRng.getState());
    return copy;
  }
}

/** Default model: `defaultArch(numClasses, inputs)` initialised from `seed`. */
export function createDefaultModel(seed = 0, numClasses = 24, inputs = 63): Sequential {
  return new Sequential(defaultArch(numClasses, inputs), seed);
}

function makeParam(layer: Dense, index: number, kind: 'W' | 'b'): Param {
  return {
    name: `dense${index}.${kind}`,
    layer: index,
    kind,
    value: kind === 'W' ? layer.W.data : layer.b,
    grad: kind === 'W' ? layer.dW.data : layer.db,
    get frozen() {
      return layer.frozen;
    },
    decay: kind === 'W',
  };
}

function copyArch(arch: Arch): Arch {
  return { inputs: arch.inputs, layers: arch.layers.map((l) => ({ ...l })) };
}
