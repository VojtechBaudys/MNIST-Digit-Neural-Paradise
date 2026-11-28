import { describe, expect, it } from 'vitest';
import { ACTIVATION_NAMES, LEAKY_SLOPE, getActivation, isActivationName } from './activations';
import { numericGradient, relativeError } from './gradcheck';
import { Rng } from './rng';

/** Random z values kept away from relu's kink at 0, so central differences are valid. */
function sampleZ(rng: Rng, n: number): Float32Array {
  const z = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = rng.gaussian(0, 2);
    if (Math.abs(v) < 0.05) v += v < 0 ? -0.1 : 0.1;
    z[i] = v;
  }
  return z;
}

describe('activations', () => {
  it('compute known values', () => {
    const z = new Float32Array([-2, 0, 3]);
    const out = new Float32Array(3);
    getActivation('relu').forward(z, out);
    expect(Array.from(out)).toEqual([0, 0, 3]);
    getActivation('leakyRelu').forward(z, out);
    expect(out[0]).toBeCloseTo(-2 * LEAKY_SLOPE, 6);
    getActivation('sigmoid').forward(z, out);
    expect(out[1]).toBeCloseTo(0.5, 6);
    getActivation('tanh').forward(z, out);
    expect(out[2]).toBeCloseTo(Math.tanh(3), 6);
    getActivation('linear').forward(z, out);
    expect(Array.from(out)).toEqual([-2, 0, 3]);
  });

  it('sigmoid stays finite and saturates for extreme inputs', () => {
    const s = getActivation('sigmoid');
    expect(s.f(1000)).toBe(1);
    expect(s.f(-1000)).toBe(0);
    expect(Number.isFinite(s.f(-1e6))).toBe(true);
  });

  for (const name of ACTIVATION_NAMES) {
    it(`${name}: backward matches finite differences`, () => {
      const act = getActivation(name);
      const rng = new Rng(17);
      const n = 40;
      const z = sampleZ(rng, n);
      // Scalar loss L = Σ c_i f(z_i) with random weights c, so dL/da = c.
      const c = new Float32Array(n);
      for (let i = 0; i < n; i++) c[i] = rng.gaussian();
      const a = new Float32Array(n);
      const loss = (): number => {
        act.forward(z, a);
        let s = 0;
        for (let i = 0; i < n; i++) s += (c[i] as number) * (a[i] as number);
        return s;
      };
      loss();
      const dLdz = new Float32Array(n);
      act.backward(z, a, c, dLdz);
      const numeric = numericGradient(loss, z, 1e-3);
      expect(relativeError(dLdz, numeric)).toBeLessThan(1e-2);

      // Scalar derivative agrees with the vectorised backward.
      for (let i = 0; i < n; i++) {
        const zi = z[i] as number;
        expect(act.df(zi, act.f(zi)) * (c[i] as number)).toBeCloseTo(dLdz[i] as number, 4);
      }
    });
  }

  it('recognises activation names', () => {
    expect(isActivationName('relu')).toBe(true);
    expect(isActivationName('softmax')).toBe(false);
    expect(isActivationName(3)).toBe(false);
  });
});
