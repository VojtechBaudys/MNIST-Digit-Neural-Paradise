import { CanvasRenderer } from './CanvasRenderer';
import type { HistogramData } from './binning';
import { formatTick, linearScale, niceTicks } from './scale';
import { font } from './theme';

const BOTTOM = 18;
const TOP = 14;

/** Ink bars over a value axis with a dim zero line; the tallest count is printed top left. */
export class HistogramRenderer extends CanvasRenderer {
  private data: HistogramData = { edges: [0, 1], counts: [0] };

  setData(data: HistogramData): void {
    this.data = data;
    this.invalidate();
  }

  protected draw(ctx: CanvasRenderingContext2D): void {
    const { theme, data } = this;
    const nb = Math.min(data.counts.length, data.edges.length - 1);
    if (nb <= 0) return;
    const lo = data.edges[0] ?? 0;
    const hi = data.edges[nb] ?? 1;
    let maxCount = 0;
    for (let b = 0; b < nb; b++) maxCount = Math.max(maxCount, data.counts[b] ?? 0);

    const bottom = this.height - BOTTOM;
    const sx = linearScale(lo, hi, 0, this.width);
    const sy = linearScale(0, maxCount > 0 ? maxCount : 1, bottom, TOP);

    ctx.font = font(theme, 11);
    ctx.fillStyle = theme.dim;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText(`max ${maxCount}`, 0, 0);

    ctx.fillStyle = theme.ink;
    for (let b = 0; b < nb; b++) {
      const c = data.counts[b] ?? 0;
      if (c <= 0) continue;
      const x0 = sx(data.edges[b] ?? lo);
      const x1 = sx(data.edges[b + 1] ?? hi);
      const y = sy(c);
      const w = x1 - x0 > 3 ? x1 - x0 - 1 : x1 - x0;
      ctx.fillRect(x0, y, Math.max(0.5, w), bottom - y);
    }

    ctx.lineWidth = 1;
    if (lo < 0 && hi > 0) {
      const zx = Math.round(sx(0)) + 0.5;
      ctx.strokeStyle = theme.dim;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(zx, TOP);
      ctx.lineTo(zx, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const ticks = niceTicks(lo, hi, Math.max(2, Math.floor(this.width / 70)));
    ctx.strokeStyle = theme.ink;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(bottom) + 0.5);
    ctx.lineTo(this.width, Math.round(bottom) + 0.5);
    ctx.fillStyle = theme.dim;
    for (const t of ticks.ticks) {
      if (t < lo || t > hi) continue;
      const x = Math.round(sx(t)) + 0.5;
      ctx.moveTo(x, bottom);
      ctx.lineTo(x, bottom + 3);
      const text = formatTick(t, ticks.decimals);
      const w = ctx.measureText(text).width;
      ctx.textAlign = x - w / 2 < 0 ? 'left' : x + w / 2 > this.width ? 'right' : 'center';
      ctx.fillText(
        text,
        ctx.textAlign === 'left' ? 0 : ctx.textAlign === 'right' ? this.width : x,
        bottom + 5,
      );
    }
    ctx.stroke();
  }
}
