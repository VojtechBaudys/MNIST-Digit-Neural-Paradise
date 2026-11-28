import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { toHandFrame } from './handFrame';
import type { HandFrame } from './landmarks';

/**
 * MediaPipe Hand Landmarker wrapper. Browser only (WASM + WebGL), so it is not unit tested;
 * the result mapping lives in handFrame.ts and is.
 *
 * Assets are self-hosted by scripts/fetch-mediapipe.mjs. BASE_URL keeps them reachable when
 * the app is deployed under a sub-path. The video frame is passed un-mirrored, so MediaPipe's
 * handedness labels name the subject's hand; only the display is mirrored (CSS).
 */
const WASM_PATH = `${import.meta.env.BASE_URL}mediapipe/wasm`;
const MODEL_PATH = `${import.meta.env.BASE_URL}mediapipe/hand_landmarker.task`;

export type Delegate = 'GPU' | 'CPU';

export interface DetectResult {
  /** The first detected hand, or null. */
  frame: HandFrame | null;
  /** Wall time of the synchronous detectForVideo call, in ms. */
  ms: number;
}

export interface HandDetector {
  readonly delegate: Delegate;
  /** Run detection on the current video frame. Blocks the calling thread for `ms`. */
  detect(video: HTMLVideoElement, timestampMs: number): DetectResult;
  close(): void;
}

async function create(delegate: Delegate): Promise<HandLandmarker> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  return HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_PATH, delegate },
    runningMode: 'VIDEO',
    numHands: 1,
  });
}

/** Create a detector on the GPU delegate, falling back to the CPU if WebGL is unavailable. */
export async function createHandDetector(): Promise<HandDetector> {
  let delegate: Delegate = 'GPU';
  let landmarker: HandLandmarker;
  try {
    landmarker = await create('GPU');
  } catch {
    delegate = 'CPU';
    landmarker = await create('CPU');
  }

  let lastTs = -Infinity;
  return {
    delegate,
    detect(video, timestampMs) {
      // VIDEO mode requires strictly increasing timestamps.
      const ts = timestampMs > lastTs ? timestampMs : lastTs + 1;
      lastTs = ts;
      const t0 = performance.now();
      const result = landmarker.detectForVideo(video, ts);
      const ms = performance.now() - t0;
      return { frame: toHandFrame(result), ms };
    },
    close() {
      landmarker.close();
    },
  };
}
