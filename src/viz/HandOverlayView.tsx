import { useEffect, useRef, type RefObject } from 'react';
import type { Handedness } from '../features/landmarks';
import { liveHand, type LiveHandState } from '../features/liveHand';
import { useStoreSnapshot } from '../features/useStoreSnapshot';
import { HandOverlayRenderer, NormalizedHandRenderer } from './HandOverlay';

/**
 * Thin React wrappers: they create a renderer, subscribe it to the live hand store and redraw
 * on new data or on resize. React itself only re-renders for the aria summary (4 Hz, on change).
 */

function useLiveCanvas<R>(
  create: (canvas: HTMLCanvasElement) => R,
  draw: (renderer: R, state: LiveHandState) => void,
): RefObject<HTMLCanvasElement> {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const createRef = useRef(create);
  const drawRef = useRef(draw);
  useEffect(() => {
    createRef.current = create;
    drawRef.current = draw;
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const renderer = createRef.current(canvas);
    let last: LiveHandState | null = null;
    const redraw = (state: LiveHandState) => {
      last = state;
      drawRef.current(renderer, state);
    };
    redraw(liveHand.get());
    const unsubscribe = liveHand.subscribe((state) => {
      // Only redraw when the hand data changed, not on timing-only updates.
      if (last && state.frame === last.frame && state.vector === last.vector) {
        last = state;
        return;
      }
      redraw(state);
    });
    const ro = new ResizeObserver(() => redraw(last ?? liveHand.get()));
    ro.observe(canvas);
    return () => {
      unsubscribe();
      ro.disconnect();
    };
  }, []);

  return canvasRef;
}

const handName = (h: Handedness) => (h === 'Left' ? 'left' : 'right');

/** One-line text summary of the live hand, e.g. "Hand detected: right, 30 fps". */
export function useLiveHandSummary(): string {
  return useStoreSnapshot(liveHand, (s) => {
    if (s.frames === 0) return 'Hand detection is not running.';
    const fps = `${Math.round(s.fps)} fps`;
    return s.frame ? `Hand detected: ${handName(s.frame.handedness)}, ${fps}` : `No hand in view, ${fps}`;
  });
}

interface HandOverlayProps {
  /** The video the landmarks belong to (for its intrinsic size). */
  videoRef: RefObject<HTMLVideoElement>;
  className?: string;
}

/** Landmarks and bones drawn over the video. Mirror it together with the video. */
export function HandOverlay({ videoRef, className }: HandOverlayProps) {
  const summary = useLiveHandSummary();
  const canvasRef = useLiveCanvas(
    (canvas) => new HandOverlayRenderer(canvas),
    (renderer, state) => {
      const video = videoRef.current;
      renderer.draw(state.frame, video?.videoWidth ?? 0, video?.videoHeight ?? 0);
    },
  );
  return (
    <canvas ref={canvasRef} className={className} role="img" aria-label={`Hand landmarks. ${summary}`} />
  );
}

/** "What the network sees": the normalized 63-vector drawn as a 2D hand. */
export function NormalizedHand({ className }: { className?: string }) {
  const label = useStoreSnapshot(liveHand, (s) =>
    s.vector && s.frame
      ? `Normalized ${handName(s.frame.handedness)} hand, wrist at the origin${
          s.frame.handedness === 'Left' ? ', mirrored to a right hand' : ''
        }.`
      : 'Normalized hand. No hand in view.',
  );
  const canvasRef = useLiveCanvas(
    (canvas) => new NormalizedHandRenderer(canvas),
    (renderer, state) => renderer.draw(state.vector),
  );
  return <canvas ref={canvasRef} className={className} role="img" aria-label={label} />;
}
