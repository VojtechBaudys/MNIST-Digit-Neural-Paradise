import { useMemo, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { confusionSummary, hitTest, matrixLayout, moveCell, type Cell } from './confusion';
import { ConfusionMatrixRenderer } from './ConfusionMatrixRenderer';
import { useCanvasRenderer, useRendererEffect } from './useCanvasRenderer';
import styles from './viz.module.css';

export interface ConfusionMatrixProps {
  /** Row-major N×N counts, row = true class, column = predicted class; N = labels.length. */
  counts: ArrayLike<number>;
  labels: readonly string[];
  /** Called on click or Enter with the true and predicted class index. */
  onCellClick?: (trueIdx: number, predIdx: number) => void;
  /** Overrides the generated summary. */
  ariaLabel?: string;
}

/** 24×24 confusion matrix with hover readout, click and keyboard navigation. */
export function ConfusionMatrix({ counts, labels, onCellClick, ariaLabel }: ConfusionMatrixProps) {
  const n = labels.length;
  const [hover, setHover] = useState<Cell | null>(null);
  const { wrapRef, canvasRef, rendererRef } = useCanvasRenderer(
    (canvas) => new ConfusionMatrixRenderer(canvas),
    (width) => matrixLayout(width, n).height,
  );

  useRendererEffect(rendererRef, (r) => r.setData(counts, labels), [counts, labels]);
  useRendererEffect(rendererRef, (r) => r.setHover(hover), [hover]);

  const summary = useMemo(() => confusionSummary(counts, n), [counts, n]);
  const name = (i: number) => labels[i] ?? String(i);
  const label =
    ariaLabel ??
    [
      `Confusion matrix, ${n} classes, ${summary.total} samples`,
      summary.total > 0 ? `accuracy ${((100 * summary.correct) / summary.total).toFixed(1)} %` : 'no samples',
      ...summary.topConfusions.map((c) => `${name(c.row)} predicted as ${name(c.col)}: ${c.count}`),
    ].join('. ');

  const cellAt = (e: MouseEvent<HTMLCanvasElement>): Cell | null => {
    const r = rendererRef.current;
    if (!r) return null;
    const rect = e.currentTarget.getBoundingClientRect();
    return hitTest(r.layout, e.clientX - rect.left, e.clientY - rect.top);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLCanvasElement>) => {
    if ((e.key === 'Enter' || e.key === ' ') && hover) {
      e.preventDefault();
      onCellClick?.(hover.row, hover.col);
      return;
    }
    const next = moveCell(hover, e.key, n);
    if (next !== hover) {
      e.preventDefault();
      setHover(next);
    }
  };

  let readout = '';
  if (hover) {
    let rowSum = 0;
    for (let c = 0; c < n; c++) rowSum += counts[hover.row * n + c] ?? 0;
    const count = counts[hover.row * n + hover.col] ?? 0;
    const pct = rowSum > 0 ? ` (${((100 * count) / rowSum).toFixed(1)} % of ${name(hover.row)})` : '';
    readout = `True ${name(hover.row)}, predicted ${name(hover.col)}: ${count}${pct}`;
  }

  return (
    <figure className={styles.figure}>
      <div ref={wrapRef} className={styles.wrap}>
        <canvas
          ref={canvasRef}
          className={styles.canvas}
          role="img"
          aria-label={label}
          tabIndex={0}
          style={{ cursor: onCellClick ? 'pointer' : undefined }}
          onPointerMove={(e) => setHover(cellAt(e))}
          onPointerLeave={() => setHover(null)}
          onClick={(e) => {
            const cell = cellAt(e);
            if (cell) onCellClick?.(cell.row, cell.col);
          }}
          onKeyDown={onKeyDown}
          onBlur={() => setHover(null)}
        />
      </div>
      <p className={styles.readout} aria-live="polite">
        {readout}
      </p>
      <table className="visually-hidden">
        <caption>Confusion matrix: rows are the true class, columns the predicted class</caption>
        <thead>
          <tr>
            <td />
            {labels.map((l, i) => (
              <th key={`${l}-${i}`} scope="col">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((l, r) => (
            <tr key={`${l}-${r}`}>
              <th scope="row">{l}</th>
              {labels.map((_, c) => (
                <td key={c}>{counts[r * n + c] ?? 0}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}
