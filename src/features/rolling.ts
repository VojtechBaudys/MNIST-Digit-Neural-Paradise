/** Mean of the last `size` samples, O(1) per push. */
export class RollingAverage {
  private readonly buf: Float64Array;
  private next = 0;
  private count = 0;
  private sum = 0;

  constructor(size: number) {
    if (!Number.isInteger(size) || size < 1) throw new RangeError('size must be a positive integer');
    this.buf = new Float64Array(size);
  }

  push(value: number): void {
    if (!Number.isFinite(value)) return;
    if (this.count === this.buf.length) this.sum -= this.buf[this.next] ?? 0;
    else this.count++;
    this.buf[this.next] = value;
    this.sum += value;
    this.next = (this.next + 1) % this.buf.length;
  }

  /** 0 when empty. */
  get value(): number {
    return this.count === 0 ? 0 : this.sum / this.count;
  }

  reset(): void {
    this.next = 0;
    this.count = 0;
    this.sum = 0;
  }
}

/** Frames per second from frame timestamps (ms), averaged over the last `size` intervals. */
export class FpsMeter {
  private readonly intervals: RollingAverage;
  private last: number | null = null;

  constructor(size = 30) {
    this.intervals = new RollingAverage(size);
  }

  tick(nowMs: number): void {
    if (this.last !== null && nowMs > this.last) this.intervals.push(nowMs - this.last);
    this.last = nowMs;
  }

  get value(): number {
    const ms = this.intervals.value;
    return ms > 0 ? 1000 / ms : 0;
  }

  reset(): void {
    this.intervals.reset();
    this.last = null;
  }
}
