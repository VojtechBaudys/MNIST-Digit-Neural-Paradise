import { BarChartRenderer, DEFAULT_ROW_HEIGHT, type BarChartOptions } from './BarChartRenderer';
import type { BarDatum } from './bars';
import { useCanvasRenderer, useRendererEffect } from './useCanvasRenderer';
import styles from './viz.module.css';

export type { BarDatum } from './bars';

export interface BarChartProps extends BarChartOptions {
  data: readonly BarDatum[];
  /** Short summary for screen readers, e.g. "Validation accuracy per class". */
  ariaLabel: string;
  /** Header of the value column in the text alternative. */
  valueLabel?: string;
}

/** Per-class accuracy, samples per class and similar. */
export function BarChart({
  data,
  ariaLabel,
  valueLabel = 'Value',
  max,
  highlight,
  formatValue,
  rowHeight = DEFAULT_ROW_HEIGHT,
}: BarChartProps) {
  const { wrapRef, canvasRef, rendererRef } = useCanvasRenderer(
    (canvas) => new BarChartRenderer(canvas),
    () => Math.max(1, data.length) * rowHeight,
  );

  useRendererEffect(rendererRef, (r) => r.setOptions({ max, highlight, formatValue, rowHeight }), [
    max,
    highlight,
    formatValue,
    rowHeight,
  ]);
  useRendererEffect(rendererRef, (r) => r.setData(data), [data]);

  const fmt = formatValue ?? ((v: number) => (Number.isFinite(v) ? String(v) : '–'));

  return (
    <figure className={styles.figure}>
      <div ref={wrapRef} className={styles.wrap}>
        <canvas ref={canvasRef} className={styles.canvas} role="img" aria-label={ariaLabel} />
      </div>
      <table className="visually-hidden">
        <caption>{ariaLabel}</caption>
        <thead>
          <tr>
            <th scope="col">Label</th>
            <th scope="col">{valueLabel}</th>
          </tr>
        </thead>
        <tbody>
          {data.map((d, i) => (
            <tr key={`${d.label}-${i}`} aria-current={i === highlight ? 'true' : undefined}>
              <th scope="row">{d.label}</th>
              <td>{fmt(d.value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}
