import {
  forwardRef,
  useImperativeHandle,
  useMemo,
  useState,
  type KeyboardEvent,
  type MouseEvent,
} from 'react';
import { graphSummary, moveNode, type GraphMode, type NetworkData, type NodeInfo } from './network';
import { DEFAULT_GRAPH_OPTIONS, NetworkGraphRenderer } from './NetworkGraphRenderer';
import { useCanvasRenderer, useRendererEffect } from './useCanvasRenderer';
import styles from './viz.module.css';

export type { EdgeRef, GraphMode, LayerWeights, NetworkData, NodeInfo } from './network';

export interface NetworkGraphProps {
  data: NetworkData;
  mode?: GraphMode;
  /** Number of edges drawn, chosen by largest |w| (|dL/dW| in gradients mode). Default 300. */
  topK?: number;
  /** Show all 63 input features instead of 21 landmarks. */
  expandInput?: boolean;
  /** Allow the signal pulse animation; always off under prefers-reduced-motion. Default true. */
  motion?: boolean;
  height?: number;
  /** Hovered or keyboard-focused node, or null. */
  onHover?: (info: NodeInfo | null) => void;
  /** Click or Enter on an output node. */
  onOutputClick?: (classIdx: number) => void;
  /** Overrides the generated summary. */
  ariaLabel?: string;
}

export interface NetworkGraphHandle {
  /** Duration of the last frame (selection, bucketing and drawing) in milliseconds. */
  readonly lastRenderMs: number;
  /** Plays one forward-pass signal pulse, unless motion is off. */
  pulse(): void;
}

/** The network graph: layers as columns, edges by weight, gradient or live contribution. */
export const NetworkGraph = forwardRef<NetworkGraphHandle, NetworkGraphProps>(function NetworkGraph(
  {
    data,
    mode = DEFAULT_GRAPH_OPTIONS.mode,
    topK = DEFAULT_GRAPH_OPTIONS.topK,
    expandInput = DEFAULT_GRAPH_OPTIONS.expandInput,
    motion = DEFAULT_GRAPH_OPTIONS.motion,
    height = 420,
    onHover,
    onOutputClick,
    ariaLabel,
  },
  ref,
) {
  const [info, setInfo] = useState<NodeInfo | null>(null);
  const { wrapRef, canvasRef, rendererRef } = useCanvasRenderer(
    (canvas) => new NetworkGraphRenderer(canvas),
    () => height,
  );

  useImperativeHandle(
    ref,
    () => ({
      get lastRenderMs() {
        return rendererRef.current?.lastRenderMs ?? 0;
      },
      pulse() {
        rendererRef.current?.pulse();
      },
    }),
    [rendererRef],
  );

  useRendererEffect(
    rendererRef,
    (r) => {
      r.onHover = (next) => {
        setInfo(next);
        onHover?.(next);
      };
      r.onOutputClick = (i) => onOutputClick?.(i);
    },
    [onHover, onOutputClick],
  );
  useRendererEffect(rendererRef, (r) => r.setOptions({ mode, topK, expandInput, motion }), [
    mode,
    topK,
    expandInput,
    motion,
  ]);
  useRendererEffect(rendererRef, (r) => r.setData(data), [data]);

  const summary = useMemo(
    () => graphSummary(data, mode, !expandInput, topK),
    [data, mode, expandInput, topK],
  );
  const label =
    ariaLabel ??
    `Network ${summary.architecture}, ${mode} mode, ${summary.shownEdges} of ${summary.totalEdges} edges shown` +
      (summary.topOutputs.length > 0
        ? `. Top predictions: ${summary.topOutputs.map((o) => `${o.label} ${(o.value * 100).toFixed(0)} %`).join(', ')}`
        : '');

  const pointer = (e: MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return rendererRef.current?.hitTest(e.clientX - rect.left, e.clientY - rect.top) ?? null;
  };

  const onKeyDown = (e: KeyboardEvent<HTMLCanvasElement>) => {
    const r = rendererRef.current;
    if (!r) return;
    if ((e.key === 'Enter' || e.key === ' ') && r.hovered) {
      e.preventDefault();
      r.activate(r.hovered);
      return;
    }
    const next = moveNode(r.hovered, e.key, r.columnSizes);
    if (next !== r.hovered) {
      e.preventDefault();
      r.setHover(next);
    }
  };

  const fmt = (v: number | null) => (v === null ? '–' : v.toFixed(3));
  const readout = info
    ? `${info.label} · value ${fmt(info.value)}` +
      (info.bias !== null ? ` · bias ${fmt(info.bias)}` : '') +
      (info.incoming[0] ? ` · strongest in ${fmt(info.incoming[0].value)}` : '') +
      (info.outgoing[0] ? ` · strongest out ${fmt(info.outgoing[0].value)}` : '')
    : '';

  return (
    <figure className={styles.figure}>
      <div ref={wrapRef} className={styles.wrap}>
        <canvas
          ref={canvasRef}
          className={styles.canvas}
          role="img"
          aria-label={label}
          tabIndex={0}
          onPointerMove={(e) => rendererRef.current?.setHover(pointer(e))}
          onPointerLeave={() => rendererRef.current?.setHover(null)}
          onClick={(e) => rendererRef.current?.activate(pointer(e))}
          onKeyDown={onKeyDown}
          onBlur={() => rendererRef.current?.setHover(null)}
        />
      </div>
      <p className={styles.readout} aria-live="polite">
        {readout}
      </p>
      <div className="visually-hidden">
        <p>{label}.</p>
        <p>Strongest edges:</p>
        <ul>
          {summary.strongest.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ul>
      </div>
    </figure>
  );
});
