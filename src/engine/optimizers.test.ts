import { describe, expect, it } from 'vitest';
import type { Param } from './model';
import { Adam, Momentum, SGD, createOptimizer, defaultOptimizerConfig, scheduledLr } from './optimizers';

function param(values: number[], grads: number[], opts: { decay?: boolean; frozen?: boolean } = {}): Param {
  return {
    name: 'p',
    layer: 0,
    kind: 'W',
    value: Float32Array.from(values),
    grad: Float32Array.from(grads),
    frozen: opts.frozen ?? false,
    decay: opts.decay ?? true,
  };
}

describe('SGD', () => {
  it('steps against the gradient', () => {
    const p = param([1, -1], [0.5, -2]);
    new SGD({ lr: 0.1 }).step([p]);
    expect(p.value[0]).toBeCloseTo(0.95, 6);
    expect(p.value[1]).toBeCloseTo(-0.8, 6);
  });

  it('applies L2 only to params with decay and leaves grads untouched', () => {
    const w = param([2], [0]);
    const b = param([2], [0], { decay: false });
    new SGD({ lr: 0.1, l2: 0.5 }).step([w, b]);
    expect(w.value[0]).toBeCloseTo(2 - 0.1 * 0.5 * 2, 6);
    expect(b.value[0]).toBe(2);
    expect(w.grad[0]).toBe(0);
  });

  it('skips frozen params', () => {
    const p = param([1], [1], { frozen: true });
    new SGD({ lr: 0.1 }).step([p]);
    expect(p.value[0]).toBe(1);
  });
});

describe('Momentum', () => {
  it('accumulates velocity', () => {
    const p = param([0], [1]);
    const opt = new Momentum({ lr: 0.1, momentum: 0.9 });
    opt.step([p]); // v = 1, w = -0.1
    opt.step([p]); // v = 1.9, w = -0.29
    expect(p.value[0]).toBeCloseTo(-0.29, 6);
    opt.reset();
    opt.step([p]); // velocity cleared: v = 1
    expect(p.value[0]).toBeCloseTo(-0.39, 6);
  });
});

describe('Adam', () => {
  it('takes a first step of size lr regardless of gradient scale', () => {
    for (const g of [1e-4, 1, 1e4]) {
      const p = param([0], [g]);
      new Adam({ lr: 0.01 }).step([p]);
      expect(p.value[0]).toBeCloseTo(-0.01, 5);
    }
  });

  it('matches a hand-computed second step', () => {
    const p = param([1], [0.5]);
    const opt = new Adam({ lr: 0.1, beta1: 0.9, beta2: 0.999, eps: 1e-8 });
    opt.step([p]);
    p.grad[0] = -1;
    opt.step([p]);
    const m = 0.9 * (0.1 * 0.5) + 0.1 * -1;
    const v = 0.999 * (0.001 * 0.25) + 0.001 * 1;
    const mHat = m / (1 - 0.9 ** 2);
    const vHat = v / (1 - 0.999 ** 2);
    expect(p.value[0]).toBeCloseTo(1 - 0.1 - (0.1 * mHat) / (Math.sqrt(vHat) + 1e-8), 5);
  });

  it('minimises a quadratic', () => {
    const p = param([5, -3], [0, 0]);
    const opt = new Adam({ lr: 0.1 });
    for (let i = 0; i < 500; i++) {
      p.grad[0] = 2 * (p.value[0] ?? 0);
      p.grad[1] = 2 * (p.value[1] ?? 0);
      opt.step([p]);
    }
    expect(Math.abs(p.value[0] ?? 1)).toBeLessThan(1e-2);
    expect(Math.abs(p.value[1] ?? 1)).toBeLessThan(1e-2);
  });
});

describe('learning-rate schedules', () => {
  it('constant and missing schedules keep the base rate', () => {
    expect(scheduledLr(0.1, undefined, 100)).toBe(0.1);
    expect(scheduledLr(0.1, { type: 'constant' }, 100)).toBe(0.1);
  });

  it('step schedule decays every stepSize steps', () => {
    const s = { type: 'step' as const, stepSize: 10, gamma: 0.5 };
    expect(scheduledLr(1, s, 9)).toBe(1);
    expect(scheduledLr(1, s, 10)).toBe(0.5);
    expect(scheduledLr(1, s, 25)).toBe(0.25);
  });

  it('cosine schedule goes from base to minLr and holds', () => {
    const s = { type: 'cosine' as const, totalSteps: 100, minLr: 0.1 };
    expect(scheduledLr(1, s, 0)).toBeCloseTo(1, 6);
    expect(scheduledLr(1, s, 50)).toBeCloseTo(0.55, 6);
    expect(scheduledLr(1, s, 100)).toBeCloseTo(0.1, 6);
    expect(scheduledLr(1, s, 500)).toBeCloseTo(0.1, 6);
  });

  it('optimizers follow their schedule', () => {
    const opt = new SGD({ lr: 1, schedule: { type: 'step', stepSize: 1, gamma: 0.5 } });
    const p = param([0], [1]);
    expect(opt.currentLr()).toBe(1);
    opt.step([p]);
    expect(opt.currentLr()).toBe(0.5);
    opt.step([p]);
    expect(p.value[0]).toBeCloseTo(-1.5, 6);
    expect(opt.t).toBe(2);
  });
});

describe('createOptimizer', () => {
  it('builds each type and validates lr', () => {
    expect(createOptimizer({ type: 'sgd', lr: 0.1 })).toBeInstanceOf(SGD);
    expect(createOptimizer({ type: 'momentum', lr: 0.1 })).toBeInstanceOf(Momentum);
    const adam = createOptimizer(defaultOptimizerConfig());
    expect(adam).toBeInstanceOf(Adam);
    expect(adam.config).toMatchObject({ type: 'adam', lr: 1e-3, l2: 1e-4 });
    expect(() => createOptimizer({ type: 'sgd', lr: 0 })).toThrow();
  });
});
