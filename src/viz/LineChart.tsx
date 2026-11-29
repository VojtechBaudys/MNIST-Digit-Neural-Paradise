import { useMemo, useRef } from 'react';
import { LineChartRenderer, type LineChartOptions, type LineSeriesDef } from './LineChartRenderer';
import { useCanvasRenderer, useRendererEffect } from './useCanvasRenderer';
import styles from './viz.module.css';

export interface LineSeries extends LineSeriesDef {
  /** Treated as append-only: new trailing points are appended, not redrawn from scratch. */
  x: ArrayLike<number>;
  y: ArrayLike<number>;
}

export interface LineChartProps extends LineChartOptions {
  series: readonly LineSeries[];
  /** Short summary for screen readers, e.g. "Loss per epoch, train and validation". */
  ariaLabel: string;
  /** Change it when the history is replaced (new run) so every series is reloaded. */
  resetKey?: string | number;
  /** Shown after the legend, e.g. "x: epoch". */
  xLabel?: string;
  height?: number;
}

/** Train vs validation curves and similar. Legend and data table are DOM text. */
export function LineChart({
  series,
  ariaLabel,
  resetKey,
  xLabel,
  height = 200,
  yDomain,
  yScale,
  formatX,
  formatY,
}: LineChartProps) {
  const { wrapRef, canvasRef, rendererRef } = useCanvasRenderer(
    (canvas) => new LineChartRenderer(canvas),
    () => height,
  );
  const synced = useRef<{ key: unknown; lengths: Map<string, number> }>({
    key: undefined,
    lengths: new Map(),
  });

  useRendererEffect(rendererRef, (r) => r.setOptions({ yDomain, yScale, formatX, formatY }), [
    yDomain?.[0],
    yDomain?.[1],
    yScale,
    formatX,
    formatY,
  ]);

  useRendererEffect(
    rendererRef,
    (r) => {
      const state = synced.current;
      const reset = state.key !== resetKey;
      state.key = resetKey;
      r.setSeries(series.map(({ id, label, variant }) => ({ id, label, variant })));
      for (const s of series) {
        const n = Math.min(s.x.length, s.y.length);
        const have = reset ? 0 : (state.lengths.get(s.id) ?? 0);
        if (n < have || have === 0 || r.pointCount(s.id) !== have) {
          r.setPoints(s.id, s.x, s.y);
        } else {
          for (let i = have; i < n; i++) r.append(s.id, s.x[i] ?? Number.NaN, s.y[i] ?? Number.NaN);
        }
        state.lengths.set(s.id, n);
      }
    },
    [series, resetKey],
  );

  const rows = useMemo(() => series.map((s) => ({ s, ...summarize(s.y) })), [series]);
  const fmt = (v: number) => (Number.isFinite(v) ? (formatY ? formatY(v) : v.toPrecision(3)) : '–');

  return (
    <figure className={styles.figure}>
      <ul className={styles.legend} aria-hidden="true">
        {series.map((s) => (
          <li key={s.id} className={styles.legendItem}>
            <span className={`${styles.swatch} ${styles[s.variant ?? 'solid']}`} />
            {s.label}
          </li>
        ))}
        {xLabel ? <li>{xLabel}</li> : null}
      </ul>
      <div ref={wrapRef} className={styles.wrap}>
        <canvas ref={canvasRef} className={styles.canvas} role="img" aria-label={ariaLabel} />
      </div>
      <table className="visually-hidden">
        <caption>{ariaLabel}</caption>
        <thead>
          <tr>
            <th scope="col">Series</th>
            <th scope="col">Points</th>
            <th scope="col">Last</th>
            <th scope="col">Min</th>
            <th scope="col">Max</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ s, count, last, min, max }) => (
            <tr key={s.id}>
              <th scope="row">{s.label}</th>
              <td>{count}</td>
              <td>{fmt(last)}</td>
              <td>{fmt(min)}</td>
              <td>{fmt(max)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

function summarize(y: ArrayLike<number>) {
  let min = Infinity;
  let max = -Infinity;
  let last = Number.NaN;
  for (let i = 0; i < y.length; i++) {
    const v = y[i] ?? Number.NaN;
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    last = v;
  }
  return { count: y.length, last, min, max };
}
