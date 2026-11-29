import { useMemo } from 'react';
import { histogram, type HistogramData } from './binning';
import { HistogramRenderer } from './HistogramRenderer';
import { useCanvasRenderer, useRendererEffect } from './useCanvasRenderer';
import styles from './viz.module.css';

export type { HistogramData } from './binning';

export interface HistogramProps {
  /** Precomputed bins (e.g. from the worker snapshot). Takes precedence over `values`. */
  data?: HistogramData;
  /** Raw values to bin here, e.g. a layer's weights. */
  values?: ArrayLike<number>;
  bins?: number;
  /** Binning range for `values`; defaults to their extent. */
  range?: readonly [number, number];
  /** Short summary for screen readers, e.g. "Layer 1 weights". */
  ariaLabel: string;
  height?: number;
}

/** Weight distribution of one layer. */
export function Histogram({ data, values, bins = 30, range, ariaLabel, height = 96 }: HistogramProps) {
  const { wrapRef, canvasRef, rendererRef } = useCanvasRenderer(
    (canvas) => new HistogramRenderer(canvas),
    () => height,
  );
  const binned = useMemo<HistogramData>(
    () => data ?? histogram(values ?? [], bins, range),
    [data, values, bins, range],
  );
  useRendererEffect(rendererRef, (r) => r.setData(binned), [binned]);

  const nb = Math.min(binned.counts.length, binned.edges.length - 1);
  let total = 0;
  for (let b = 0; b < nb; b++) total += binned.counts[b] ?? 0;
  const lo = binned.edges[0] ?? 0;
  const hi = binned.edges[nb] ?? 0;
  const summary = `${ariaLabel}: ${total} values from ${lo.toPrecision(3)} to ${hi.toPrecision(3)} in ${nb} bins`;

  return (
    <figure className={styles.figure}>
      <div ref={wrapRef} className={styles.wrap}>
        <canvas ref={canvasRef} className={styles.canvas} role="img" aria-label={summary} />
      </div>
      <table className="visually-hidden">
        <caption>{summary}</caption>
        <thead>
          <tr>
            <th scope="col">From</th>
            <th scope="col">To</th>
            <th scope="col">Count</th>
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: nb }, (_, b) => (
            <tr key={b}>
              <td>{(binned.edges[b] ?? 0).toPrecision(3)}</td>
              <td>{(binned.edges[b + 1] ?? 0).toPrecision(3)}</td>
              <td>{binned.counts[b] ?? 0}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}
