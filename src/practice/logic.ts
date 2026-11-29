/**
 * Practice logic (PLAN.md 2.6), free of React and the DOM so it is unit-tested.
 */

/** Exponential moving average over probability vectors. */
export class ProbSmoother {
  private state: Float32Array | null = null;

  constructor(readonly alpha = 0.4) {}

  /** Returns the smoothed vector (an internal buffer; copy it to keep it). */
  push(p: ArrayLike<number>): Float32Array {
    if (!this.state || this.state.length !== p.length) {
      this.state = Float32Array.from(p);
      return this.state;
    }
    const a = this.alpha;
    for (let i = 0; i < p.length; i++) this.state[i] = a * (p[i] ?? 0) + (1 - a) * this.state[i]!;
    return this.state;
  }

  reset(): void {
    this.state = null;
  }
}

export interface PassConfig {
  threshold: number;
  holdMs: number;
  cooldownMs: number;
}

export const DEFAULT_PASS_CONFIG: PassConfig = { threshold: 0.8, holdMs: 600, cooldownMs: 400 };

export type PassPhase = 'no-hand' | 'searching' | 'holding' | 'passed' | 'next';

export interface PassUpdate {
  phase: PassPhase;
  /** 0..1 progress of the current hold. */
  progress: number;
  /** True exactly once per letter, on the first frame with a hand in view. */
  attemptStarted: boolean;
  /** True exactly once, on the frame the letter is passed. */
  justPassed: boolean;
}

/**
 * A pass is p(target) ≥ threshold sustained for holdMs. After a pass there is a cooldown,
 * then phase 'next' asks for the next letter. Frames without a hand reset the hold and do
 * not start an attempt.
 */
export class PassDetector {
  private holdStart: number | null = null;
  private passedAt: number | null = null;
  private attempted = false;

  constructor(readonly cfg: PassConfig = DEFAULT_PASS_CONFIG) {}

  update(nowMs: number, pTarget: number | null): PassUpdate {
    if (this.passedAt !== null) {
      const done = nowMs - this.passedAt >= this.cfg.cooldownMs;
      return { phase: done ? 'next' : 'passed', progress: 1, attemptStarted: false, justPassed: false };
    }
    if (pTarget === null) {
      this.holdStart = null;
      return { phase: 'no-hand', progress: 0, attemptStarted: false, justPassed: false };
    }
    const attemptStarted = !this.attempted;
    this.attempted = true;
    if (pTarget < this.cfg.threshold) {
      this.holdStart = null;
      return { phase: 'searching', progress: 0, attemptStarted, justPassed: false };
    }
    this.holdStart ??= nowMs;
    const held = nowMs - this.holdStart;
    if (held >= this.cfg.holdMs) {
      this.passedAt = nowMs;
      return { phase: 'passed', progress: 1, attemptStarted, justPassed: true };
    }
    return { phase: 'holding', progress: held / this.cfg.holdMs, attemptStarted, justPassed: false };
  }

  /** Starts a new letter. */
  reset(): void {
    this.holdStart = null;
    this.passedAt = null;
    this.attempted = false;
  }
}

export interface LetterStats {
  attempts: number;
  passes: number;
}

/** Pass rate with a weak prior, so unseen letters count as weak (0.5 with no data). */
export function smoothedPassRate(s: LetterStats | undefined): number {
  return ((s?.passes ?? 0) + 1) / ((s?.attempts ?? 0) + 2);
}

/**
 * Picks the next letter, favouring weak letters: weight = 1 − smoothed pass rate.
 * Never repeats `last` when there is another option.
 */
export function pickNextLetter(
  letters: readonly string[],
  stats: Readonly<Record<string, LetterStats>>,
  last: string | null,
  rand: () => number,
): string | null {
  const pool = letters.length > 1 ? letters.filter((l) => l !== last) : [...letters];
  if (pool.length === 0) return null;
  const weights = pool.map((l) => 1 - smoothedPassRate(stats[l]) + 0.05);
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rand() * total;
  for (let i = 0; i < pool.length; i++) {
    r -= weights[i]!;
    if (r < 0) return pool[i]!;
  }
  return pool[pool.length - 1]!;
}

/** Indices of the k largest values, descending. */
export function topK(values: ArrayLike<number>, k: number): number[] {
  return Array.from({ length: values.length }, (_, i) => i)
    .sort((a, b) => (values[b] ?? 0) - (values[a] ?? 0))
    .slice(0, k);
}
