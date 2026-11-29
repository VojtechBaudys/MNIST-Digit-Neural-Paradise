import { describe, expect, it } from 'vitest';
import { ACTIVATION_NAMES } from './activations';
import { numericGradient, relativeError } from './gradcheck';
import { Dense, defaultInit } from './layers';
import { Rng } from './rng';
import { type Mat, fromRows, zeros } from './tensor';

function randomMat(rng: Rng, rows: number, cols: number, std = 1): Mat {
  const m = zeros(rows, cols);
  for (let i = 0; i < m.data.length; i++) m.data[i] = rng.gaussian(0, std);
  return m;
}

describe('Dense', () => {
  it('computes z = xW + b and a = f(z)', () => {
    const layer = new Dense(2, 2, 'relu');
    layer.W.data.set([1, -1, 2, 1]); // W = [[1, -1], [2, 1]]
    layer.b.set([0.5, -10]);
    const out = layer.forward(fromRows([[1, 2]]));
    expect(Array.from(layer.z?.data ?? [])).toEqual([5.5, -9]);
    expect(Array.from(out.data)).toEqual([5.5, 0]);
    expect(layer.x?.data[1]).toBe(2);
  });

  it('initialises with He or Xavier variance and zero biases', () => {
    const rng = new Rng(1);
    const he = new Dense(200, 100, 'relu', { rng });
    const xav = new Dense(200, 100, 'tanh', { rng });
    expect(he.init).toBe('he');
    expect(xav.init).toBe('xavier');
    const variance = (m: Float32Array): number => m.reduce((s, v) => s + v * v, 0) / m.length;
    expect(variance(he.W.data)).toBeCloseTo(2 / 200, 3);
    expect(variance(xav.W.data)).toBeCloseTo(2 / 300, 3);
    expect(he.b.every((v) => v === 0)).toBe(true);
    expect(defaultInit('leakyRelu')).toBe('he');
    expect(defaultInit('sigmoid')).toBe('xavier');
    expect(he.paramCount).toBe(200 * 100 + 100);
  });

  it('rejects invalid configuration and input', () => {
    expect(() => new Dense(0, 2)).toThrow();
    expect(() => new Dense(2, 2, 'relu', { dropout: 1 })).toThrow();
    const layer = new Dense(3, 2);
    expect(() => layer.backward(zeros(1, 2))).toThrow();
    expect(() => layer.forward(zeros(1, 2))).toThrow();
    layer.forward(zeros(1, 3));
    expect(() => layer.backward(zeros(2, 2))).toThrow();
  });

  it('reuses its buffers for the same batch size', () => {
    const layer = new Dense(3, 4, 'relu', { rng: new Rng(2) });
    const a = layer.forward(zeros(5, 3));
    const b = layer.forward(zeros(5, 3));
    const c = layer.forward(zeros(2, 3));
    expect(b).toBe(a);
    expect(c).not.toBe(a);
    expect(layer.forward(zeros(5, 3))).toBe(a);
  });

  for (const act of ACTIVATION_NAMES) {
    it(`${act}: gradients for W, b and x match finite differences`, () => {
      const rng = new Rng(21);
      const layer = new Dense(4, 3, act, { rng });
      layer.b.set([0.1, -0.2, 0.3]);
      const x = randomMat(rng, 5, 4);
      const c = randomMat(rng, 5, 3); // L = Σ c ⊙ out, so dL/dout = c
      const loss = (): number => {
        const out = layer.forward(x);
        let s = 0;
        for (let i = 0; i < out.data.length; i++) s += (out.data[i] as number) * (c.data[i] as number);
        return s;
      };
      loss();
      const dx = layer.backward(c);
      const dW = Float32Array.from(layer.dW.data);
      const db = Float32Array.from(layer.db);
      const dxCopy = Float32Array.from(dx?.data ?? []);
      expect(relativeError(dW, numericGradient(loss, layer.W.data))).toBeLessThan(1e-2);
      expect(relativeError(db, numericGradient(loss, layer.b))).toBeLessThan(1e-2);
      expect(relativeError(dxCopy, numericGradient(loss, x.data))).toBeLessThan(1e-2);
    });
  }

  it('skips the input gradient when asked', () => {
    const layer = new Dense(2, 2, 'relu', { rng: new Rng(4) });
    layer.forward(fromRows([[1, 1]]));
    expect(layer.backward(fromRows([[1, 1]]), false)).toBeNull();
  });

  describe('dropout', () => {
    it('is a no-op at inference time', () => {
      const layer = new Dense(3, 50, 'relu', { rng: new Rng(5), dropout: 0.5 });
      const x = randomMat(new Rng(6), 4, 3);
      const out = layer.forward(x, false, new Rng(7));
      expect(Array.from(out.data)).toEqual(Array.from(layer.a?.data ?? []));
    });

    it('zeroes about the dropout rate and rescales the rest, deterministically per seed', () => {
      const layer = new Dense(3, 500, 'linear', { rng: new Rng(5), dropout: 0.3 });
      layer.b.fill(1);
      layer.W.data.fill(0); // a = 1 everywhere
      const x = zeros(4, 3);
      const out = Float32Array.from(layer.forward(x, true, new Rng(8)).data);
      const zerosCount = out.filter((v) => v === 0).length;
      expect(zerosCount / out.length).toBeGreaterThan(0.25);
      expect(zerosCount / out.length).toBeLessThan(0.35);
      for (const v of out) if (v !== 0) expect(v).toBeCloseTo(1 / 0.7, 5);
      const again = layer.forward(x, true, new Rng(8)).data;
      expect(Array.from(again)).toEqual(Array.from(out));
    });

    it('backpropagates through the dropout mask (finite differences with a fixed mask)', () => {
      const rng = new Rng(9);
      const layer = new Dense(4, 6, 'tanh', { rng, dropout: 0.4 });
      const x = randomMat(rng, 3, 4);
      const c = randomMat(rng, 3, 6);
      const seed = 1234;
      const loss = (): number => {
        const out = layer.forward(x, true, new Rng(seed)); // same mask every call
        let s = 0;
        for (let i = 0; i < out.data.length; i++) s += (out.data[i] as number) * (c.data[i] as number);
        return s;
      };
      loss();
      layer.backward(c);
      const dW = Float32Array.from(layer.dW.data);
      expect(relativeError(dW, numericGradient(loss, layer.W.data))).toBeLessThan(1e-2);
    });
  });
});
