import { CanvasRenderer } from './CanvasRenderer';
import { formatTick, linearScale, logTicks, niceTicks, type NiceTicks } from './scale';
import { SeriesBuffer } from './SeriesBuffer';
import { font } from './theme';

/** `solid` is ink (the primary series, e.g. train); `dashed` and `dotted` are dim. */
export type LineVariant = 'solid' | 'dashed' | 'dotted';

export interface LineSeriesDef {
  id: string;
  label: string;
  variant?: LineVariant;
}

export interface LineChartOptions {
  /** Fixed y domain, e.g. [0, 1] for accuracy. Defaults to the data extent. */
  yDomain?: readonly [number, number];
  /** `log` suits gradient norms (vanishing or exploding). Non-positive values are skipped. */
  yScale?: 'linear' | 'log';
  /** Formats y tick labels. Defaults to the tick step's decimals. */
  formatY?: (value: number) => string;
  /** Formats x tick labels. */
  formatX?: (value: number) => string;
}

const MARGIN = { top: 8, right: 12, bottom: 22, left: 8 };
const TICK_FONT_SIZE = 11;

export const LINE_DASH: Record<LineVariant, number[]> = { solid: [], dashed: [5, 3], dotted: [1.5, 3] };

export class LineChartRenderer extends CanvasRenderer {
  private defs: LineSeriesDef[] = [];
  private readonly buffers = new Map<string, SeriesBuffer>();
  private options: LineChartOptions = {};

  setSeries(defs: readonly LineSeriesDef[]): void {
    this.defs = defs.slice();
    const ids = new Set(defs.map((d) => d.id));
    for (const id of this.buffers.keys()) if (!ids.has(id)) this.buffers.delete(id);
    for (const d of defs) if (!this.buffers.has(d.id)) this.buffers.set(d.id, new SeriesBuffer());
    this.invalidate();
  }

  setOptions(options: LineChartOptions): void {
    this.options = { ...options };
    this.invalidate();
  }

  /** Replaces a series' points. */
  setPoints(id: string, xs: ArrayLike<number>, ys: ArrayLike<number>): void {
    this.buffer(id).set(xs, ys);
    this.invalidate();
  }

  /** Appends one point; cheap enough to call for every training batch. */
  append(id: string, x: number, y: number): void {
    this.buffer(id).append(x, y);
    this.invalidate();
  }

  pointCount(id: string): number {
    return this.buffers.get(id)?.length ?? 0;
  }

  private buffer(id: string): SeriesBuffer {
    let b = this.buffers.get(id);
    if (!b) {
      b = new SeriesBuffer();
      this.buffers.set(id, b);
    }
    return b;
  }

  protected draw(ctx: CanvasRenderingContext2D): void {
    const { theme, options } = this;
    const log = options.yScale === 'log';
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const b of this.buffers.values()) {
      if (b.minX < minX) minX = b.minX;
      if (b.maxX > maxX) maxX = b.maxX;
      const lo = log ? b.minPositiveY : b.minY;
      if (lo < minY) minY = lo;
      if (b.maxY > maxY) maxY = b.maxY;
    }
    if (!Number.isFinite(minX)) {
      minX = 0;
      maxX = 1;
    }
    if (options.yDomain) [minY, maxY] = options.yDomain;
    if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
      minY = log ? 0.1 : 0;
      maxY = 1;
    }

    const yTicks: NiceTicks = log ? logTicks(minY, maxY) : niceTicks(minY, maxY, 5);
    const xTicks = niceTicks(minX, maxX === minX ? minX + 1 : maxX, Math.max(2, Math.floor(this.width / 80)));
    const fmtY =
      options.formatY ??
      // Log ticks are powers of ten: print each with its own decimals (0.01, 0.1, 1).
      ((v: number) => formatTick(v, log ? Math.max(0, -Math.floor(Math.log10(v))) : yTicks.decimals));
    const fmtX = options.formatX ?? ((v: number) => formatTick(v, xTicks.decimals));

    ctx.font = font(theme, TICK_FONT_SIZE);
    let labelW = 0;
    for (const t of yTicks.ticks) labelW = Math.max(labelW, ctx.measureText(fmtY(t)).width);
    const left = MARGIN.left + Math.ceil(labelW) + 6;
    const right = this.width - MARGIN.right;
    const top = MARGIN.top;
    const bottom = this.height - MARGIN.bottom;
    if (right <= left || bottom <= top) return;

    const yDom: [number, number] = log
      ? [Math.log10(yTicks.min), Math.log10(yTicks.max)]
      : options.yDomain
        ? [options.yDomain[0], options.yDomain[1]]
        : [yTicks.min, yTicks.max];
    const sx = linearScale(xTicks.min, xTicks.max, left, right);
    const sy = linearScale(yDom[0], yDom[1], bottom, top);
    const yOf = (v: number) => sy(log ? Math.log10(v) : v);

    // Grid and y ticks.
    ctx.lineWidth = 1;
    ctx.strokeStyle = theme.soft;
    ctx.fillStyle = theme.dim;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.beginPath();
    for (const t of yTicks.ticks) {
      const y = Math.round(yOf(t)) + 0.5;
      if (y < top - 1 || y > bottom + 1) continue;
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.fillText(fmtY(t), left - 6, y);
    }
    ctx.stroke();

    // X axis and ticks.
    ctx.strokeStyle = theme.ink;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(bottom) + 0.5);
    ctx.lineTo(right, Math.round(bottom) + 0.5);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of xTicks.ticks) {
      const x = Math.round(sx(t)) + 0.5;
      if (x < left - 1 || x > right + 1) continue;
      ctx.moveTo(x, bottom);
      ctx.lineTo(x, bottom + 4);
      ctx.fillText(fmtX(t), x, bottom + 6);
    }
    ctx.stroke();

    // Series, clipped to the plot area.
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 1, right - left, bottom - top + 2);
    ctx.clip();
    ctx.lineWidth = 1.5;
    ctx.lineJoin = 'round';
    for (let i = this.defs.length - 1; i >= 0; i--) {
      const def = this.defs[i];
      if (!def) continue;
      const b = this.buffers.get(def.id);
      if (!b || b.length === 0) continue;
      const variant = def.variant ?? 'solid';
      ctx.strokeStyle = variant === 'solid' ? theme.ink : theme.dim;
      ctx.setLineDash(LINE_DASH[variant]);
      ctx.beginPath();
      let pen = false;
      for (let k = 0; k < b.length; k++) {
        const xv = b.xs[k] ?? Number.NaN;
        const yv = b.ys[k] ?? Number.NaN;
        if (!Number.isFinite(xv) || !Number.isFinite(yv) || (log && yv <= 0)) {
          pen = false;
          continue;
        }
        const x = sx(xv);
        const y = yOf(yv);
        if (pen) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        pen = true;
      }
      if (b.length === 1) {
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillRect(sx(b.xs[0] ?? 0) - 1.5, yOf(b.ys[0] ?? 0) - 1.5, 3, 3);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }
}
