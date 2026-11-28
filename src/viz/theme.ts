/**
 * Canvas colours and fonts, read from the CSS custom properties in `src/styles/tokens.css`
 * so every canvas matches the DOM. The fallbacks are the same token values, used in Node
 * (tests) or before the stylesheet has loaded.
 */
export interface VizTheme {
  bg: string;
  ink: string;
  dim: string;
  soft: string;
  accent: string;
  fontSans: string;
  fontMono: string;
}

export const FALLBACK_THEME: Readonly<VizTheme> = {
  bg: '#ffffff',
  ink: '#111111',
  dim: '#595959',
  soft: '#e4e4e4',
  accent: '#d7261e',
  fontSans: "'Archivo', system-ui, sans-serif",
  fontMono: "'IBM Plex Mono', ui-monospace, monospace",
};

const TOKEN_NAMES: Record<keyof VizTheme, string> = {
  bg: '--bg',
  ink: '--ink',
  dim: '--dim',
  soft: '--soft',
  accent: '--accent',
  fontSans: '--font-sans',
  fontMono: '--font-mono',
};

/** Reads the theme from computed styles. Missing or empty properties use the fallback. */
export function readTheme(el?: Element): VizTheme {
  const theme: VizTheme = { ...FALLBACK_THEME };
  if (typeof getComputedStyle !== 'function') return theme;
  const target = el ?? (typeof document !== 'undefined' ? document.documentElement : undefined);
  if (!target) return theme;
  const style = getComputedStyle(target);
  for (const key of Object.keys(TOKEN_NAMES) as (keyof VizTheme)[]) {
    const value = style.getPropertyValue(TOKEN_NAMES[key]).trim();
    if (value) theme[key] = value;
  }
  return theme;
}

/**
 * Returns `color` with the given alpha as an `rgba()` string. Accepts `#rgb`, `#rrggbb`
 * and `rgb()/rgba()`; anything else is returned unchanged (alpha cannot be applied).
 */
export function withAlpha(color: string, alpha: number): string {
  const a = Math.round(Math.min(1, Math.max(0, alpha)) * 1000) / 1000;
  const rgb = parseRgb(color);
  if (!rgb) return color;
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a})`;
}

export function parseRgb(color: string): [number, number, number] | null {
  const c = color.trim();
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(c);
  if (hex) {
    let h = hex[1] ?? '';
    if (h.length === 3) h = h.replace(/./g, (ch) => ch + ch);
    const n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const fn = /^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i.exec(c);
  if (fn) return [Number(fn[1]), Number(fn[2]), Number(fn[3])];
  return null;
}

/** A canvas `font` shorthand. IBM Plex Mono digits are fixed width, so numbers stay tabular. */
export function font(theme: VizTheme, size: number, family: 'mono' | 'sans' = 'mono', weight = 400): string {
  return `${weight} ${size}px ${family === 'mono' ? theme.fontMono : theme.fontSans}`;
}

/**
 * Sizes the canvas backing store for the device pixel ratio and returns a context whose
 * coordinates are CSS pixels.
 */
export function setupCanvas(canvas: HTMLCanvasElement, cssW: number, cssH: number): CanvasRenderingContext2D {
  const dpr = typeof window !== 'undefined' && window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
  const w = Math.max(1, Math.round(cssW * dpr));
  const h = Math.max(1, Math.round(cssH * dpr));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context is not available');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

export function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
    : false;
}
