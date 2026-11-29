import { useEffect, useRef } from 'react';
import { NormalizedHandRenderer } from './HandOverlay';

interface StaticHandProps {
  /** The 63 normalized features. */
  vector: Float32Array;
  /** Text alternative for the drawing. */
  ariaLabel: string;
  /** Write each landmark's index next to its dot. */
  numbered?: boolean;
  /** Flip x for display, to match the mirrored camera view. Default false. */
  mirror?: boolean;
  className?: string;
}

/** A fixed 63-vector drawn as a hand (not the live camera). Redraws on new data and on resize. */
export function StaticHand({
  vector,
  ariaLabel,
  numbered = false,
  mirror = false,
  className,
}: StaticHandProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<NormalizedHandRenderer | null>(null);
  const drawRef = useRef(() => {});

  useEffect(() => {
    drawRef.current = () => rendererRef.current?.draw(vector, numbered);
    drawRef.current();
  }, [vector, numbered]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    rendererRef.current = new NormalizedHandRenderer(canvas, mirror);
    drawRef.current();
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => drawRef.current()) : null;
    ro?.observe(canvas);
    let alive = true;
    void document.fonts?.ready.then(() => {
      if (alive) drawRef.current();
    });
    return () => {
      alive = false;
      ro?.disconnect();
      rendererRef.current = null;
    };
  }, [mirror]);

  return <canvas ref={canvasRef} className={className} role="img" aria-label={ariaLabel} />;
}
