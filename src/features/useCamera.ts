import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { classifyCameraError, openCamera, startFrameLoop, stopStream, type CameraStatus } from './camera';
import type { HandDetector } from './handLandmarker';
import { liveHand, LiveHandTracker } from './liveHand';
import { DEFAULT_NORMALIZE_CONFIG, type NormalizeConfig } from './normalize';

export type DetectorStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface UseCamera {
  status: CameraStatus;
  detector: DetectorStatus;
  /** Attach to the <video> element that shows the stream. */
  videoRef: RefObject<HTMLVideoElement>;
  /** Ask for the camera, then start hand detection. Call from a user gesture. */
  start: () => Promise<void>;
  /** Stop detection and release the camera. */
  stop: () => void;
}

// One detector per page: loading the WASM and the model is the slow part, so keep it across
// camera restarts. Detection runs on the main thread (see docs/PLAN.md 2.1).
let detectorPromise: Promise<HandDetector> | null = null;
function getDetector(): Promise<HandDetector> {
  detectorPromise ??= import('./handLandmarker').then((m) => m.createHandDetector());
  detectorPromise.catch(() => {
    detectorPromise = null;
  });
  return detectorPromise;
}

/**
 * Camera permission flow plus the detection loop. Status changes go through React state;
 * per-frame results go to the `liveHand` store, so the component does not re-render per frame.
 */
export function useCamera(cfg: NormalizeConfig = DEFAULT_NORMALIZE_CONFIG): UseCamera {
  const [status, setStatus] = useState<CameraStatus>('idle');
  const [detector, setDetector] = useState<DetectorStatus>('idle');
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const stopLoopRef = useRef<(() => void) | null>(null);
  const runRef = useRef(0);
  const cfgRef = useRef(cfg);
  useEffect(() => {
    cfgRef.current = cfg;
  });

  const release = useCallback(() => {
    runRef.current++;
    stopLoopRef.current?.();
    stopLoopRef.current = null;
    stopStream(streamRef.current);
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    liveHand.set({ ...liveHand.get(), frame: null, vector: null, fps: 0, detectMs: 0 });
  }, []);

  const stop = useCallback(() => {
    release();
    setStatus('idle');
    setDetector('idle');
  }, [release]);

  const start = useCallback(async () => {
    release();
    const run = runRef.current;
    const stale = () => run !== runRef.current;
    setStatus('requesting');

    let stream: MediaStream;
    try {
      stream = await openCamera();
    } catch (err) {
      if (!stale()) setStatus(classifyCameraError(err));
      return;
    }
    if (stale()) {
      stopStream(stream);
      return;
    }
    streamRef.current = stream;

    const video = videoRef.current;
    if (!video) {
      release();
      setStatus('error');
      return;
    }
    video.srcObject = stream;
    try {
      await video.play();
    } catch (err) {
      if (stale()) return;
      release();
      setStatus(classifyCameraError(err));
      return;
    }
    if (stale()) return;
    setStatus('live');
    for (const track of stream.getVideoTracks()) {
      track.addEventListener('ended', () => {
        if (stale()) return;
        release();
        setStatus('no-camera');
        setDetector('idle');
      });
    }

    setDetector('loading');
    let det: HandDetector;
    try {
      det = await getDetector();
    } catch {
      if (!stale()) setDetector('error');
      return;
    }
    if (stale()) return;
    setDetector('ready');

    const tracker = new LiveHandTracker(liveHand, cfgRef.current);
    tracker.start(det.delegate);
    stopLoopRef.current = startFrameLoop(video, (now) => {
      if (video.readyState < 2) return;
      try {
        tracker.update(det.detect(video, now), now);
      } catch {
        stopLoopRef.current?.();
        stopLoopRef.current = null;
        setDetector('error');
      }
    });
  }, [release]);

  // Release the camera when the component using it unmounts.
  useEffect(() => release, [release]);

  return { status, detector, videoRef, start, stop };
}
