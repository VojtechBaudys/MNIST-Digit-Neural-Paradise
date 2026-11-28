/**
 * Camera access and the per-frame loop. The stream stays on this device: frames go only to
 * MediaPipe running locally.
 */

export type CameraStatus = 'idle' | 'requesting' | 'live' | 'denied' | 'no-camera' | 'error';

export const CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  video: { facingMode: 'user', width: 640, height: 480 },
  audio: false,
};

function errorName(err: unknown): string {
  if (typeof err === 'object' && err !== null && 'name' in err && typeof err.name === 'string') {
    return err.name;
  }
  return '';
}

/** Map a getUserMedia rejection to a camera status. */
export function classifyCameraError(err: unknown): Extract<CameraStatus, 'denied' | 'no-camera' | 'error'> {
  switch (errorName(err)) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      return 'denied';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return 'no-camera';
    default:
      return 'error';
  }
}

export class CameraUnsupportedError extends Error {
  override name = 'CameraUnsupportedError';
}

/** Ask for the front camera at 640×480. Rejects with the browser's error (see classifyCameraError). */
export async function openCamera(): Promise<MediaStream> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    throw new CameraUnsupportedError('Camera access is not available in this browser or context.');
  }
  return navigator.mediaDevices.getUserMedia(CAMERA_CONSTRAINTS);
}

export function stopStream(stream: MediaStream | null): void {
  stream?.getTracks().forEach((t) => t.stop());
}

/**
 * Call `onFrame(nowMs)` once per new video frame. Uses requestVideoFrameCallback where
 * available, otherwise requestAnimationFrame filtered on `currentTime` changes.
 * Returns a function that stops the loop.
 */
export function startFrameLoop(video: HTMLVideoElement, onFrame: (nowMs: number) => void): () => void {
  let stopped = false;

  // Not in every browser yet, whatever lib.dom says.
  if (typeof video.requestVideoFrameCallback === 'function') {
    let handle = 0;
    const step: VideoFrameRequestCallback = (now) => {
      if (stopped) return;
      onFrame(now);
      handle = video.requestVideoFrameCallback(step);
    };
    handle = video.requestVideoFrameCallback(step);
    return () => {
      stopped = true;
      video.cancelVideoFrameCallback(handle);
    };
  }

  let handle = 0;
  let lastTime = -1;
  const step = (now: number) => {
    if (stopped) return;
    if (video.readyState >= 2 && video.currentTime !== lastTime) {
      lastTime = video.currentTime;
      onFrame(now);
    }
    handle = requestAnimationFrame(step);
  };
  handle = requestAnimationFrame(step);
  return () => {
    stopped = true;
    cancelAnimationFrame(handle);
  };
}
