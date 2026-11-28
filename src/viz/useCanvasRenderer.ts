import { useEffect, useLayoutEffect, useRef, type RefObject } from 'react';
import type { CanvasRenderer } from './CanvasRenderer';

export interface CanvasRendererHandle<R extends CanvasRenderer> {
  /** Attach to the element whose width the canvas follows. */
  wrapRef: RefObject<HTMLDivElement>;
  canvasRef: RefObject<HTMLCanvasElement>;
  /** The live renderer. Set before any effect declared after this hook runs. */
  rendererRef: RefObject<R | null>;
}

/**
 * Creates a renderer for the canvas, keeps its size in sync with the wrapper's width via
 * ResizeObserver, re-reads the theme once the web fonts are loaded, and destroys it on
 * unmount. Declare data effects after calling this hook: effects run in order, so the
 * renderer exists by then.
 */
export function useCanvasRenderer<R extends CanvasRenderer>(
  create: (canvas: HTMLCanvasElement) => R,
  heightFor: (width: number) => number,
): CanvasRendererHandle<R> {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<R | null>(null);
  const createRef = useRef(create);
  const heightRef = useRef(heightFor);
  const widthRef = useRef(0);

  useLayoutEffect(() => {
    createRef.current = create;
    heightRef.current = heightFor;
    const renderer = rendererRef.current;
    if (renderer && widthRef.current > 0) renderer.resize(widthRef.current, heightFor(widthRef.current));
  });

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const renderer = createRef.current(canvas);
    rendererRef.current = renderer;
    const apply = (width: number) => {
      widthRef.current = width;
      if (width > 0) renderer.resize(width, heightRef.current(width));
    };
    apply(wrap.clientWidth);
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver === 'function') {
      observer = new ResizeObserver((entries) => {
        const entry = entries[entries.length - 1];
        if (entry) apply(entry.contentRect.width);
      });
      observer.observe(wrap);
    }
    let alive = true;
    if (typeof document !== 'undefined' && document.fonts) {
      void document.fonts.ready.then(() => {
        if (alive) renderer.refreshTheme();
      });
    }
    return () => {
      alive = false;
      observer?.disconnect();
      renderer.destroy();
      rendererRef.current = null;
    };
  }, []);

  return { wrapRef, canvasRef, rendererRef };
}

/** Runs `effect` with the renderer whenever `deps` change. */
export function useRendererEffect<R extends CanvasRenderer>(
  rendererRef: RefObject<R | null>,
  effect: (renderer: R) => void,
  deps: readonly unknown[],
): void {
  const effectRef = useRef(effect);
  useLayoutEffect(() => {
    effectRef.current = effect;
  });
  useEffect(() => {
    const renderer = rendererRef.current;
    if (renderer) effectRef.current(renderer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
