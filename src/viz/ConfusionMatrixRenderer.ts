import { CanvasRenderer } from './CanvasRenderer';
import { matrixLayout, rowNormalize, type Cell, type MatrixLayout } from './confusion';
import { font, withAlpha } from './theme';

/** Minimum alpha for a non-zero cell, so a single misclassification stays visible. */
const MIN_ALPHA = 0.08;

/**
 * N×N confusion matrix. Cell intensity is accent alpha of the row-normalized count
 * (recall per true class) on a --soft hairline grid. Counts are printed when cells are large enough.
 */
export class ConfusionMatrixRenderer extends CanvasRenderer {
  private counts: ArrayLike<number> = [];
  private labels: readonly string[] = [];
  private norm: Float32Array = new Float32Array(0);
  private hover: Cell | null = null;
  layout: MatrixLayout = matrixLayout(0, 0);

  setData(counts: ArrayLike<number>, labels: readonly string[]): void {
    this.counts = counts;
    this.labels = labels;
    this.norm = rowNormalize(counts, labels.length);
    this.layout = matrixLayout(this.width, labels.length);
    this.invalidate();
  }

  setHover(cell: Cell | null): void {
    if (cell?.row === this.hover?.row && cell?.col === this.hover?.col) return;
    this.hover = cell;
    this.invalidate();
  }

  protected override onResize(): void {
    this.layout = matrixLayout(this.width, this.labels.length);
  }

  protected draw(ctx: CanvasRenderingContext2D): void {
    const { theme, labels, norm, counts, hover } = this;
    const { n, x0, y0, cell } = this.layout;
    if (n === 0) return;
    const showCounts = cell >= 20;
    const labelSize = cell >= 14 ? 11 : 9;

    // Axis titles.
    ctx.fillStyle = theme.dim;
    ctx.font = font(theme, 11, 'sans');
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText('predicted', x0, 0);
    ctx.save();
    ctx.translate(0, y0);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'right';
    ctx.fillText('true', 0, 0);
    ctx.restore();

    // Class labels.
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {
      const label = labels[i] ?? String(i);
      const c = x0 + i * cell + cell / 2;
      ctx.font = font(theme, labelSize, 'mono', hover?.col === i ? 700 : 400);
      ctx.fillStyle = hover?.col === i ? theme.ink : theme.dim;
      ctx.fillText(label, c, y0 - 9);
      ctx.font = font(theme, labelSize, 'mono', hover?.row === i ? 700 : 400);
      ctx.fillStyle = hover?.row === i ? theme.ink : theme.dim;
      ctx.fillText(label, x0 - 9, y0 + i * cell + cell / 2);
    }

    // A --soft hairline grid behind the cells; empty cells stay background so that any
    // count, however small, reads darker than no count.
    const inner = cell > 6 ? cell - 1 : cell;
    ctx.fillStyle = theme.soft;
    ctx.fillRect(x0 - 1, y0 - 1, n * cell + 1, n * cell + 1);
    ctx.font = font(theme, Math.min(11, cell - 9));
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const k = r * n + c;
        const count = counts[k] ?? 0;
        const v = norm[k] ?? 0;
        const x = x0 + c * cell;
        const y = y0 + r * cell;
        const alpha = count > 0 ? Math.max(MIN_ALPHA, v) : 0;
        ctx.fillStyle = theme.bg;
        ctx.fillRect(x, y, inner, inner);
        if (count > 0) {
          ctx.fillStyle = withAlpha(theme.accent, alpha);
          ctx.fillRect(x, y, inner, inner);
        }
        if (showCounts && count > 0) {
          ctx.fillStyle = alpha > 0.5 ? theme.bg : theme.ink;
          ctx.fillText(String(count), x + inner / 2, y + inner / 2 + 0.5);
        }
      }
    }

    if (hover && hover.row < n && hover.col < n) {
      ctx.strokeStyle = theme.ink;
      ctx.lineWidth = 2;
      ctx.strokeRect(x0 + hover.col * cell, y0 + hover.row * cell, inner, inner);
    }
  }
}
