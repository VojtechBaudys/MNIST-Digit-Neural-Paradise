/** Pure layout helpers for the horizontal bar chart. */

export interface BarDatum {
  label: string;
  value: number;
}

/** The bar scale maximum: `max` if given and positive, else the largest finite value (at least a tiny epsilon). */
export function barMax(data: readonly BarDatum[], max?: number): number {
  if (max !== undefined && max > 0 && Number.isFinite(max)) return max;
  let m = 0;
  for (const d of data) if (Number.isFinite(d.value) && d.value > m) m = d.value;
  return m > 0 ? m : 1;
}

/** Filled length of a bar in pixels, clamped to [0, trackWidth]. Non-finite values are empty. */
export function barLength(value: number, max: number, trackWidth: number): number {
  if (!Number.isFinite(value) || !(max > 0) || trackWidth <= 0) return 0;
  return Math.min(trackWidth, Math.max(0, (value / max) * trackWidth));
}
