import { readTheme, setupCanvas, type VizTheme } from './theme';

/**
 * Base class for the framework-free renderers. It owns the canvas size and theme and
 * coalesces every `invalidate()` into at most one draw per animation frame, so a
 * renderer only redraws when its data, size or theme changed.
 */
export abstract class CanvasRenderer {
  protected readonly canvas: HTMLCanvasElement;
  protected ctx: CanvasRenderingContext2D | null = null;
  protected width = 0;
  protected height = 0;
  protected theme: VizTheme;
  private frame = 0;
  private destroyed = false;
  /** Duration of the last draw in milliseconds. */
  lastRenderMs = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.theme = readTheme(canvas);
  }

  /** Sets the size in CSS pixels. */
  resize(width: number, height: number): void {
    const w = Math.max(0, Math.floor(width));
    const h = Math.max(0, Math.floor(height));
    if (w === this.width && h === this.height && this.ctx) return;
    this.width = w;
    this.height = h;
    this.ctx = w > 0 && h > 0 ? setupCanvas(this.canvas, w, h) : null;
    this.onResize();
    this.invalidate();
  }

  /** Re-reads the CSS tokens, e.g. after the web fonts finished loading. */
  refreshTheme(): void {
    this.theme = readTheme(this.canvas);
    this.invalidate();
  }

  /** Schedules a redraw on the next animation frame. Several calls draw once. */
  invalidate(): void {
    if (this.destroyed || this.frame) return;
    if (typeof requestAnimationFrame !== 'function') {
      this.render();
      return;
    }
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.render();
    });
  }

  destroy(): void {
    this.destroyed = true;
    if (this.frame && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  /** Draws synchronously. Prefer `invalidate()`. */
  render(): void {
    const ctx = this.ctx;
    if (!ctx || this.destroyed) return;
    const t0 = performance.now();
    ctx.clearRect(0, 0, this.width, this.height);
    this.draw(ctx);
    this.lastRenderMs = performance.now() - t0;
  }

  protected onResize(): void {}

  protected abstract draw(ctx: CanvasRenderingContext2D): void;
}
