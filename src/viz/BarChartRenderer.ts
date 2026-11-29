import { barLength, barMax, type BarDatum } from './bars';
import { CanvasRenderer } from './CanvasRenderer';
import { font } from './theme';

export interface BarChartOptions {
  /** Scale maximum, e.g. 1 for accuracy. Defaults to the largest value. */
  max?: number;
  /** Index drawn in accent (the target or predicted class). */
  highlight?: number | null;
  formatValue?: (value: number) => string;
  rowHeight?: number;
}

export const BAR_HEIGHT = 8;
export const DEFAULT_ROW_HEIGHT = 20;
const GAP = 8;

/** Horizontal labelled bars: 8px bars on a --soft track, --ink fill, accent highlight. */
export class BarChartRenderer extends CanvasRenderer {
  private data: readonly BarDatum[] = [];
  private options: BarChartOptions = {};

  setData(data: readonly BarDatum[]): void {
    this.data = data;
    this.invalidate();
  }

  setOptions(options: BarChartOptions): void {
    this.options = { ...options };
    this.invalidate();
  }

  protected draw(ctx: CanvasRenderingContext2D): void {
    const { theme, data, options } = this;
    const rowH = options.rowHeight ?? DEFAULT_ROW_HEIGHT;
    const max = barMax(data, options.max);
    const fmt = options.formatValue ?? ((v: number) => (Number.isFinite(v) ? String(v) : '–'));

    const labelFont = font(theme, 12, 'sans');
    const labelBold = font(theme, 12, 'sans', 700);
    const valueFont = font(theme, 11);
    ctx.font = labelBold;
    let labelW = 0;
    for (const d of data) labelW = Math.max(labelW, ctx.measureText(d.label).width);
    ctx.font = valueFont;
    let valueW = 0;
    for (const d of data) valueW = Math.max(valueW, ctx.measureText(fmt(d.value)).width);

    const trackX = Math.ceil(labelW) + GAP;
    const trackW = this.width - trackX - Math.ceil(valueW) - GAP;
    ctx.textBaseline = 'middle';

    data.forEach((d, i) => {
      const cy = i * rowH + rowH / 2;
      const hi = i === options.highlight;
      ctx.fillStyle = theme.ink;
      ctx.font = hi ? labelBold : labelFont;
      ctx.textAlign = 'left';
      ctx.fillText(d.label, 0, cy);

      const y = Math.round(cy - BAR_HEIGHT / 2);
      if (trackW > 0) {
        ctx.fillStyle = theme.soft;
        ctx.fillRect(trackX, y, trackW, BAR_HEIGHT);
        ctx.fillStyle = hi ? theme.accent : theme.ink;
        ctx.fillRect(trackX, y, barLength(d.value, max, trackW), BAR_HEIGHT);
      }

      ctx.font = valueFont;
      ctx.fillStyle = hi ? theme.ink : theme.dim;
      ctx.textAlign = 'right';
      ctx.fillText(fmt(d.value), this.width, cy);
    });
  }
}
