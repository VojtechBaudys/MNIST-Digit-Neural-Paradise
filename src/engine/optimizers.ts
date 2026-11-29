/**
 * First-order optimizers over `Param`s (see model.ts).
 *
 * L2 weight decay is the classic coupled form: the optimizer uses `g + l2 · w` as the gradient,
 * i.e. it minimises `loss + (l2 / 2) · Σ w²` over weights (biases are excluded via `Param.decay`).
 * For Adam this is "Adam with L2", not AdamW. Frozen params are skipped entirely.
 * Gradient buffers are only read, never modified, so metrics still see the raw loss gradient.
 */
import type { Param } from './model';

export type LrSchedule =
  | { type: 'constant' }
  /** Multiply the rate by `gamma` every `stepSize` optimizer steps. */
  | { type: 'step'; stepSize: number; gamma: number }
  /** Cosine decay from the base rate to `minLr` over `totalSteps`, then hold at `minLr`. */
  | { type: 'cosine'; totalSteps: number; minLr?: number };

export type OptimizerType = 'sgd' | 'momentum' | 'adam';

export interface OptimizerConfig {
  type: OptimizerType;
  lr: number;
  /** L2 weight decay coefficient. Default 0. */
  l2?: number;
  /** Momentum coefficient (momentum only). Default 0.9. */
  momentum?: number;
  /** Adam β1. Default 0.9. */
  beta1?: number;
  /** Adam β2. Default 0.999. */
  beta2?: number;
  /** Adam ε. Default 1e-8. */
  eps?: number;
  schedule?: LrSchedule;
}

/** Learning rate after `step` completed optimizer steps. */
export function scheduledLr(baseLr: number, schedule: LrSchedule | undefined, step: number): number {
  if (!schedule || schedule.type === 'constant') return baseLr;
  if (schedule.type === 'step') {
    return baseLr * Math.pow(schedule.gamma, Math.floor(step / Math.max(1, schedule.stepSize)));
  }
  const minLr = schedule.minLr ?? 0;
  const t = Math.min(1, step / Math.max(1, schedule.totalSteps));
  return minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos(Math.PI * t));
}

export abstract class Optimizer {
  readonly config: OptimizerConfig;
  /** Number of completed `step` calls. */
  t = 0;

  constructor(config: OptimizerConfig) {
    if (!(config.lr > 0)) throw new Error(`optimizer: lr must be > 0, got ${config.lr}`);
    this.config = { ...config };
  }

  /** Learning rate the next `step` will use. */
  currentLr(): number {
    return scheduledLr(this.config.lr, this.config.schedule, this.t);
  }

  /** Applies one update to every non-frozen param using its current `grad`. */
  step(params: readonly Param[]): void {
    const lr = this.currentLr();
    this.t++;
    const l2 = this.config.l2 ?? 0;
    for (const p of params) {
      if (p.frozen) continue;
      this.update(p, lr, p.decay ? l2 : 0);
    }
  }

  /** Clears the step count and any per-parameter state. */
  reset(): void {
    this.t = 0;
    this.clearState();
  }

  protected abstract update(p: Param, lr: number, l2: number): void;
  protected abstract clearState(): void;
}

export class SGD extends Optimizer {
  constructor(config: Omit<OptimizerConfig, 'type'>) {
    super({ ...config, type: 'sgd' });
  }

  protected update(p: Param, lr: number, l2: number): void {
    const w = p.value;
    const g = p.grad;
    for (let i = 0; i < w.length; i++) {
      const wi = w[i] as number;
      w[i] = wi - lr * ((g[i] as number) + l2 * wi);
    }
  }

  protected clearState(): void {}
}

/** Classical momentum: `v ← μ·v + g`, `w ← w − lr·v`. */
export class Momentum extends Optimizer {
  private readonly velocity = new Map<Float32Array, Float32Array>();

  constructor(config: Omit<OptimizerConfig, 'type'>) {
    super({ ...config, type: 'momentum' });
  }

  protected update(p: Param, lr: number, l2: number): void {
    const mu = this.config.momentum ?? 0.9;
    const v = stateFor(this.velocity, p.value);
    const w = p.value;
    const g = p.grad;
    for (let i = 0; i < w.length; i++) {
      const wi = w[i] as number;
      const vi = mu * (v[i] as number) + (g[i] as number) + l2 * wi;
      v[i] = vi;
      w[i] = wi - lr * vi;
    }
  }

  protected clearState(): void {
    this.velocity.clear();
  }
}

/** Adam with bias correction. */
export class Adam extends Optimizer {
  private readonly m = new Map<Float32Array, Float32Array>();
  private readonly v = new Map<Float32Array, Float32Array>();

  constructor(config: Omit<OptimizerConfig, 'type'>) {
    super({ ...config, type: 'adam' });
  }

  protected update(p: Param, lr: number, l2: number): void {
    const b1 = this.config.beta1 ?? 0.9;
    const b2 = this.config.beta2 ?? 0.999;
    const eps = this.config.eps ?? 1e-8;
    // `t` was already incremented by step(), so it is the 1-based step number here.
    const c1 = 1 / (1 - Math.pow(b1, this.t));
    const c2 = 1 / (1 - Math.pow(b2, this.t));
    const m = stateFor(this.m, p.value);
    const v = stateFor(this.v, p.value);
    const w = p.value;
    const g = p.grad;
    for (let i = 0; i < w.length; i++) {
      const wi = w[i] as number;
      const gi = (g[i] as number) + l2 * wi;
      const mi = b1 * (m[i] as number) + (1 - b1) * gi;
      const vi = b2 * (v[i] as number) + (1 - b2) * gi * gi;
      m[i] = mi;
      v[i] = vi;
      w[i] = wi - (lr * (mi * c1)) / (Math.sqrt(vi * c2) + eps);
    }
  }

  protected clearState(): void {
    this.m.clear();
    this.v.clear();
  }
}

/** Per-parameter state buffer, allocated once on first use. */
function stateFor(map: Map<Float32Array, Float32Array>, key: Float32Array): Float32Array {
  let s = map.get(key);
  if (!s) {
    s = new Float32Array(key.length);
    map.set(key, s);
  }
  return s;
}

export function createOptimizer(config: OptimizerConfig): Optimizer {
  switch (config.type) {
    case 'sgd':
      return new SGD(config);
    case 'momentum':
      return new Momentum(config);
    case 'adam':
      return new Adam(config);
  }
}

/** Default optimizer settings: Adam, lr 1e-3, L2 1e-4. */
export function defaultOptimizerConfig(): OptimizerConfig {
  return { type: 'adam', lr: 1e-3, l2: 1e-4 };
}
