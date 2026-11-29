/**
 * Pure helpers for the confusion matrix. `counts` is row-major N×N: row = true class,
 * column = predicted class.
 */

export interface MatrixLayout {
  n: number;
  /** Left edge of the first cell column. */
  x0: number;
  /** Top edge of the first cell row. */
  y0: number;
  /** Cell edge length in CSS pixels. */
  cell: number;
  width: number;
  height: number;
}

export interface Cell {
  row: number;
  col: number;
}

/** Space for the axis title plus the class labels on the top and left edges. */
export const MATRIX_GUTTER = 34;

export function matrixLayout(width: number, n: number, gutter = MATRIX_GUTTER): MatrixLayout {
  const cell = n > 0 ? Math.max(4, Math.floor((width - gutter) / n)) : 0;
  return { n, x0: gutter, y0: gutter, cell, width: gutter + cell * n, height: gutter + cell * n };
}

/** The cell under (x, y) in CSS pixels, or null outside the grid. */
export function hitTest(layout: MatrixLayout, x: number, y: number): Cell | null {
  const { n, x0, y0, cell } = layout;
  if (cell <= 0 || x < x0 || y < y0) return null;
  const col = Math.floor((x - x0) / cell);
  const row = Math.floor((y - y0) / cell);
  if (col >= n || row >= n) return null;
  return { row, col };
}

/** Each row divided by its sum (0 for empty rows), so intensity reads as recall per class. */
export function rowNormalize(counts: ArrayLike<number>, n: number): Float32Array {
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++) {
    let sum = 0;
    for (let c = 0; c < n; c++) sum += Math.max(0, counts[r * n + c] ?? 0);
    if (sum <= 0) continue;
    for (let c = 0; c < n; c++) out[r * n + c] = Math.max(0, counts[r * n + c] ?? 0) / sum;
  }
  return out;
}

export interface ConfusionSummary {
  total: number;
  correct: number;
  /** Largest off-diagonal cells, largest first. */
  topConfusions: (Cell & { count: number })[];
}

export function confusionSummary(counts: ArrayLike<number>, n: number, top = 3): ConfusionSummary {
  let total = 0;
  let correct = 0;
  const off: (Cell & { count: number })[] = [];
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const v = counts[r * n + c] ?? 0;
      total += v;
      if (r === c) correct += v;
      else if (v > 0) off.push({ row: r, col: c, count: v });
    }
  }
  off.sort((a, b) => b.count - a.count || a.row - b.row || a.col - b.col);
  return { total, correct, topConfusions: off.slice(0, top) };
}

/** Keyboard navigation: arrow keys move the focused cell, clamped to the grid. */
export function moveCell(cell: Cell | null, key: string, n: number): Cell | null {
  if (n <= 0) return null;
  if (!cell)
    return ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home'].includes(key)
      ? { row: 0, col: 0 }
      : null;
  const clamp = (v: number) => Math.min(n - 1, Math.max(0, v));
  switch (key) {
    case 'ArrowUp':
      return { row: clamp(cell.row - 1), col: cell.col };
    case 'ArrowDown':
      return { row: clamp(cell.row + 1), col: cell.col };
    case 'ArrowLeft':
      return { row: cell.row, col: clamp(cell.col - 1) };
    case 'ArrowRight':
      return { row: cell.row, col: clamp(cell.col + 1) };
    case 'Home':
      return { row: cell.row, col: 0 };
    case 'End':
      return { row: cell.row, col: n - 1 };
    default:
      return cell;
  }
}
