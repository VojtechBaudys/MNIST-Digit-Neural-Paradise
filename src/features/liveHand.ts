import type { DetectResult, Delegate } from './handLandmarker';
import type { HandFrame } from './landmarks';
import { DEFAULT_NORMALIZE_CONFIG, normalizeFrame, type NormalizeConfig } from './normalize';
import { FpsMeter, RollingAverage } from './rolling';
import { createStore, type Store } from './store';

/** Latest detection, published once per processed video frame. */
export interface LiveHandState {
  /** The detected hand, or null when no hand is in view. */
  frame: HandFrame | null;
  /** normalize(frame) with the active config, or null when no hand is in view. */
  vector: Float32Array | null;
  /** Rolling mean of detectForVideo wall time, ms. */
  detectMs: number;
  /** Rolling processed frames per second. */
  fps: number;
  /** Frames processed since the detector started. */
  frames: number;
  /** Delegate MediaPipe ended up on, or null before it is ready. */
  delegate: Delegate | null;
}

export const INITIAL_LIVE_HAND: LiveHandState = Object.freeze({
  frame: null,
  vector: null,
  detectMs: 0,
  fps: 0,
  frames: 0,
  delegate: null,
});

/** The app-wide live hand store. Canvases subscribe to it directly. */
export const liveHand: Store<LiveHandState> = createStore<LiveHandState>(INITIAL_LIVE_HAND);

/**
 * The first detect calls include shader compilation and warm-up (over a second on some GPUs),
 * so they are left out of the detect-time average.
 */
export const WARMUP_FRAMES = 5;

/** Turns detector results into LiveHandState: normalization plus rolling timings. */
export class LiveHandTracker {
  private readonly detectMs = new RollingAverage(30);
  private readonly fps = new FpsMeter(30);
  private frames = 0;
  private delegate: Delegate | null = null;

  constructor(
    private readonly store: Store<LiveHandState>,
    private readonly cfg: NormalizeConfig = DEFAULT_NORMALIZE_CONFIG,
    private readonly warmupFrames = WARMUP_FRAMES,
  ) {}

  start(delegate: Delegate): void {
    this.detectMs.reset();
    this.fps.reset();
    this.frames = 0;
    this.delegate = delegate;
    this.store.set({ ...INITIAL_LIVE_HAND, delegate });
  }

  update(result: DetectResult, nowMs: number): void {
    this.frames++;
    if (this.frames > this.warmupFrames) this.detectMs.push(result.ms);
    this.fps.tick(nowMs);
    this.store.set({
      frame: result.frame,
      vector: result.frame ? normalizeFrame(result.frame, this.cfg) : null,
      detectMs: this.detectMs.value,
      fps: this.fps.value,
      frames: this.frames,
      delegate: this.delegate,
    });
  }

  reset(): void {
    this.delegate = null;
    this.store.set(INITIAL_LIVE_HAND);
  }
}
