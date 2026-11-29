/**
 * Decides which camera frames become samples while the user holds the record button.
 * Frames arrive at camera rate (~30 fps); we keep at most one every `intervalMs`
 * (~10 Hz) and skip frames that are nearly identical to the last kept one, because
 * consecutive frames are near-duplicates and only inflate the dataset.
 */
export interface RecorderOptions {
  /** Minimum time between kept frames. 100 ms ≈ 10 Hz. */
  intervalMs: number;
  /** Frames whose RMS distance to the last kept frame is below this are skipped. */
  minDistance: number;
}

export const DEFAULT_RECORDER_OPTIONS: RecorderOptions = { intervalMs: 100, minDistance: 0.01 };

export type RecorderDecision = 'keep' | 'too-soon' | 'duplicate' | 'invalid';

/** Root-mean-square distance between two equal-length vectors. */
export function rmsDistance(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return Infinity;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    sum += d * d;
  }
  return Math.sqrt(sum / a.length);
}

export class Recorder {
  private lastKeptAt = -Infinity;
  private lastKept: Float32Array | null = null;
  readonly options: RecorderOptions;

  constructor(options: Partial<RecorderOptions> = {}) {
    this.options = { ...DEFAULT_RECORDER_OPTIONS, ...options };
  }

  /** Call for every frame. When it returns 'keep', store the features as a sample. */
  offer(features: Float32Array, timestampMs: number): RecorderDecision {
    for (let i = 0; i < features.length; i++) {
      if (!Number.isFinite(features[i])) return 'invalid';
    }
    if (timestampMs - this.lastKeptAt < this.options.intervalMs) return 'too-soon';
    if (this.lastKept && rmsDistance(features, this.lastKept) < this.options.minDistance) {
      return 'duplicate';
    }
    this.lastKeptAt = timestampMs;
    this.lastKept = features.slice();
    return 'keep';
  }

  reset(): void {
    this.lastKeptAt = -Infinity;
    this.lastKept = null;
  }
}
