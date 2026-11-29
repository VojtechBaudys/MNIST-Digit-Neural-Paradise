/** Axis helpers shared by the charts. Pure functions, no DOM. */

export interface NiceTicks {
  /** Rounded-down domain start (the first tick). */
  min: number;
  /** Rounded-up domain end (the last tick). */
  max: number;
  step: number;
  ticks: number[];
  /** Decimals needed to print every tick exactly. */
  decimals: number;
}

/** Heckbert's "nice number": 1, 2, 5 or 10 times a power of ten close to `x`. */
export function niceNumber(x: number, round: boolean): number {
  if (!(x > 0) || !Number.isFinite(x)) return 1;
  const exp = Math.floor(Math.log10(x));
  const base = 10 ** exp;
  const f = x / base;
  let nice: number;
  if (round) nice = f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10;
  else nice = f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10;
  return nice * base;
}

/**
 * Roughly `count` evenly spaced, human-friendly ticks that cover [min, max]. Handles
 * reversed, empty and non-finite domains.
 */
export function niceTicks(min: number, max: number, count = 5): NiceTicks {
  let lo = Number.isFinite(min) ? min : 0;
  let hi = Number.isFinite(max) ? max : lo + 1;
  if (lo > hi) [lo, hi] = [hi, lo];
  if (lo === hi) {
    const pad = lo === 0 ? 1 : Math.abs(lo) * 0.1;
    lo -= pad;
    hi += pad;
  }
  const n = Math.max(2, Math.round(count));
  const step = niceNumber(niceNumber(hi - lo, false) / (n - 1), true);
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const first = Math.floor(lo / step + 1e-9) * step;
  const last = Math.ceil(hi / step - 1e-9) * step;
  const steps = Math.round((last - first) / step);
  const ticks: number[] = [];
  for (let i = 0; i <= steps; i++) ticks.push(clean(first + i * step, decimals));
  return { min: clean(first, decimals), max: clean(last, decimals), step, ticks, decimals };
}

function clean(v: number, decimals: number): number {
  return Number(v.toFixed(decimals)) + 0; // `+ 0` turns -0 into 0
}

/** Ticks at integer powers of ten for a log axis over [min, max] (both > 0). */
export function logTicks(min: number, max: number): NiceTicks {
  const lo = Math.floor(Math.log10(min > 0 && Number.isFinite(min) ? min : 1e-6));
  let hi = Math.ceil(Math.log10(max > 0 && Number.isFinite(max) ? max : 1));
  if (hi <= lo) hi = lo + 1;
  const ticks: number[] = [];
  for (let e = lo; e <= hi; e++) ticks.push(10 ** e);
  return { min: 10 ** lo, max: 10 ** hi, step: 10, ticks, decimals: Math.max(0, -lo) };
}

/** Prints a tick with the decimals its step needs; large or tiny values use exponent form. */
export function formatTick(value: number, decimals: number): string {
  const abs = Math.abs(value);
  if (value !== 0 && (abs >= 1e5 || abs < 1e-3)) return value.toExponential(0).replace('e+', 'e');
  return value.toFixed(Math.min(decimals, 6));
}

/** A linear map from [d0, d1] to [r0, r1]. A zero-width domain maps to the range midpoint. */
export function linearScale(d0: number, d1: number, r0: number, r1: number): (v: number) => number {
  const span = d1 - d0;
  if (span === 0) {
    const mid = (r0 + r1) / 2;
    return () => mid;
  }
  const k = (r1 - r0) / span;
  return (v) => r0 + (v - d0) * k;
}
