/**
 * Growable (x, y) storage for one chart series. Appends are amortized O(1) (capacity
 * doubles) and the extent is kept up to date incrementally, so streaming a training
 * curve never rescans the history. Non-finite values are stored but ignored for the extent.
 */
export class SeriesBuffer {
  xs: Float64Array;
  ys: Float64Array;
  length = 0;
  minX = Infinity;
  maxX = -Infinity;
  minY = Infinity;
  maxY = -Infinity;
  /** Smallest y > 0, for log axes. */
  minPositiveY = Infinity;

  constructor(capacity = 64) {
    this.xs = new Float64Array(Math.max(1, capacity));
    this.ys = new Float64Array(Math.max(1, capacity));
  }

  append(x: number, y: number): void {
    if (this.length === this.xs.length) this.grow(this.length * 2);
    this.xs[this.length] = x;
    this.ys[this.length] = y;
    this.length++;
    this.extend(x, y);
  }

  set(xs: ArrayLike<number>, ys: ArrayLike<number>): void {
    const n = Math.min(xs.length, ys.length);
    this.clear();
    if (n > this.xs.length) this.grow(n);
    for (let i = 0; i < n; i++) {
      const x = xs[i] ?? Number.NaN;
      const y = ys[i] ?? Number.NaN;
      this.xs[i] = x;
      this.ys[i] = y;
      this.extend(x, y);
    }
    this.length = n;
  }

  clear(): void {
    this.length = 0;
    this.minX = this.minY = this.minPositiveY = Infinity;
    this.maxX = this.maxY = -Infinity;
  }

  /** The last y value, or NaN when empty. */
  last(): number {
    return this.length > 0 ? (this.ys[this.length - 1] ?? Number.NaN) : Number.NaN;
  }

  private extend(x: number, y: number): void {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    if (x < this.minX) this.minX = x;
    if (x > this.maxX) this.maxX = x;
    if (y < this.minY) this.minY = y;
    if (y > this.maxY) this.maxY = y;
    if (y > 0 && y < this.minPositiveY) this.minPositiveY = y;
  }

  private grow(capacity: number): void {
    const xs = new Float64Array(capacity);
    const ys = new Float64Array(capacity);
    xs.set(this.xs.subarray(0, this.length));
    ys.set(this.ys.subarray(0, this.length));
    this.xs = xs;
    this.ys = ys;
  }
}
