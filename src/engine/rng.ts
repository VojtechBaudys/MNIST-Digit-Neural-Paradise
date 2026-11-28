/**
 * Seeded pseudo-random numbers. Every random decision in the engine (weight init, shuffling, dropout)
 * goes through this module, so the same seed always reproduces the same run.
 */

/** Returns a mulberry32 generator: a fast 32-bit PRNG yielding floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Mixes a base seed with a stream id, so independent consumers (init, shuffle, dropout) get
 * uncorrelated generators from one user-facing seed.
 */
export function deriveSeed(seed: number, stream: number): number {
  let h = (seed >>> 0) ^ Math.imul(stream + 1, 0x9e3779b9);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Stateful mulberry32 wrapper whose state can be saved and restored (e.g. to pause a training run). */
export class Rng {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  /** Uniform float in [0, 1). Same sequence as `mulberry32(seed)`. */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform integer in [0, n). */
  nextInt(n: number): number {
    return Math.floor(this.next() * n);
  }

  /** Normal sample via Box–Muller. Uses two uniforms per call and keeps no spare, so state stays simple. */
  gaussian(mean = 0, std = 1): number {
    const u1 = 1 - this.next(); // (0, 1], avoids log(0)
    const u2 = this.next();
    return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  getState(): number {
    return this.state;
  }

  setState(state: number): void {
    this.state = state >>> 0;
  }
}

/** Standard normal sample from `rng`. */
export function gaussian(rng: Rng, mean = 0, std = 1): number {
  return rng.gaussian(mean, std);
}

/** Writable array-like: plain arrays and typed arrays. */
export interface MutableArrayLike<T> {
  readonly length: number;
  [index: number]: T;
}

/** Fisher–Yates shuffle driven by `rng`. */
export function shuffleInPlace<T>(arr: MutableArrayLike<T>, rng: Rng): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = rng.nextInt(i + 1);
    const tmp = arr[i] as T;
    arr[i] = arr[j] as T;
    arr[j] = tmp;
  }
}
