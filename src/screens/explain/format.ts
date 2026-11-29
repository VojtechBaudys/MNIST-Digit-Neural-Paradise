/** Number formatting for Explain: a real minus sign, fixed decimals, exponents for tiny values. */

const MINUS = '−';

/** e.g. "0.1234", "−1.5000", "3.21e−5". */
export function fmt(v: number, digits = 4): string {
  if (Number.isNaN(v)) return '—';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : `${MINUS}∞`;
  const abs = Math.abs(v);
  const body =
    abs !== 0 && abs < 10 ** -digits ? abs.toExponential(2).replace('-', MINUS) : abs.toFixed(digits);
  return v < 0 ? `${MINUS}${body}` : body;
}

/** Parses text written by `fmt` back into a number (for tests and copying). */
export function parseFmt(text: string): number {
  return Number.parseFloat(text.replaceAll(MINUS, '-'));
}

/** A term inside a sum: "+ 0.1234" or "− 0.1234". */
export function fmtTerm(v: number, digits = 4): string {
  if (Number.isNaN(v)) return '+ —';
  return v < 0 ? `${MINUS} ${fmt(-v, digits)}` : `+ ${fmt(v, digits)}`;
}

/** e.g. "42.1 %". */
export function fmtPct(p: number): string {
  if (!Number.isFinite(p)) return '—';
  return `${(p * 100).toFixed(1)} %`;
}
