import { HAND_CONNECTIONS, NUM_LANDMARKS, type HandFrame } from '../features/landmarks';

/**
 * Framework-free canvas renderers for the hand:
 * - HandOverlayRenderer draws image landmarks over the video,
 * - NormalizedHandRenderer draws the 63-number vector the network sees.
 * Both are DPR-aware and only draw when asked to (on new data or resize).
 */

export interface Palette {
  bg: string;
  ink: string;
  dim: string;
  soft: string;
}

const FALLBACK_PALETTE: Palette = { bg: '#ffffff', ink: '#111111', dim: '#595959', soft: '#e4e4e4' };

/** Read the design tokens from CSS so canvases follow tokens.css. */
export function readPalette(el: Element): Palette {
  const css = getComputedStyle(el);
  const get = (name: string, fallback: string) => css.getPropertyValue(name).trim() || fallback;
  return {
    bg: get('--bg', FALLBACK_PALETTE.bg),
    ink: get('--ink', FALLBACK_PALETTE.ink),
    dim: get('--dim', FALLBACK_PALETTE.dim),
    soft: get('--soft', FALLBACK_PALETTE.soft),
  };
}

export interface Transform2D {
  scale: number;
  dx: number;
  dy: number;
}

/** The transform CSS `object-fit: cover` applies to a src×src image in a dst×dst box. */
export function coverTransform(srcW: number, srcH: number, dstW: number, dstH: number): Transform2D {
  if (srcW <= 0 || srcH <= 0) return { scale: 1, dx: 0, dy: 0 };
  const scale = Math.max(dstW / srcW, dstH / srcH);
  return { scale, dx: (dstW - srcW * scale) / 2, dy: (dstH - srcH * scale) / 2 };
}

/**
 * Size the canvas backing store to its CSS box × devicePixelRatio and scale the context so
 * drawing happens in CSS pixels. Returns the CSS size, or null if the canvas has no 2D context.
 */
function prepare(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } | null {
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const bw = Math.max(1, Math.round(w * dpr));
  const bh = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  xs: Float64Array,
  ys: Float64Array,
  radius: (i: number) => number,
  colors: { line: string; halo: string | null; dot: string; dotStroke: string },
): void {
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const strokeBones = (width: number, color: string) => {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(xs[a] ?? 0, ys[a] ?? 0);
      ctx.lineTo(xs[b] ?? 0, ys[b] ?? 0);
    }
    ctx.stroke();
  };
  // A dark outline under a light line keeps the skeleton readable on any video background.
  if (colors.halo) strokeBones(4, colors.halo);
  strokeBones(2, colors.line);

  ctx.lineWidth = 1.5;
  ctx.fillStyle = colors.dot;
  ctx.strokeStyle = colors.dotStroke;
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    ctx.beginPath();
    ctx.arc(xs[i] ?? 0, ys[i] ?? 0, radius(i), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

/** Landmarks and bones over the video. The canvas is mirrored with the video by CSS. */
export class HandOverlayRenderer {
  private readonly xs = new Float64Array(NUM_LANDMARKS);
  private readonly ys = new Float64Array(NUM_LANDMARKS);
  private palette: Palette;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.palette = readPalette(canvas);
  }

  /**
   * @param frame the hand to draw, or null to clear
   * @param srcW intrinsic video width (for object-fit: cover alignment)
   * @param srcH intrinsic video height
   */
  draw(frame: HandFrame | null, srcW: number, srcH: number): void {
    const prepared = prepare(this.canvas);
    if (!prepared || !frame) return;
    const { ctx, w, h } = prepared;
    const sw = srcW > 0 ? srcW : w;
    const sh = srcH > 0 ? srcH : h;
    const t = coverTransform(sw, sh, w, h);
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      const p = frame.image[i];
      this.xs[i] = (p?.x ?? 0) * sw * t.scale + t.dx;
      this.ys[i] = (p?.y ?? 0) * sh * t.scale + t.dy;
    }
    const { bg, ink } = this.palette;
    drawSkeleton(ctx, this.xs, this.ys, () => 4, { line: bg, halo: ink, dot: bg, dotStroke: ink });
  }

  refreshPalette(): void {
    this.palette = readPalette(this.canvas);
  }
}

/** Fixed view of normalized space: wrist at the origin, fingers pointing up (−y). */
export const NORMALIZED_VIEW = Object.freeze({ cx: 0, cy: -0.5, halfExtent: 2.2 });

/**
 * Map normalized (x, y) to canvas CSS pixels with a fixed scale, so the drawing only moves
 * when the vector does. Returns [px, py].
 */
export function normalizedToCanvas(x: number, y: number, w: number, h: number): [number, number] {
  const s = Math.min(w, h) / (2 * NORMALIZED_VIEW.halfExtent);
  return [w / 2 + (x - NORMALIZED_VIEW.cx) * s, h / 2 + (y - NORMALIZED_VIEW.cy) * s];
}

/** Dot radius from normalized z: nearer to the camera (negative z) draws larger. */
export function depthRadius(z: number): number {
  const r = 3.5 - z * 4;
  return Math.min(7, Math.max(1.5, Number.isFinite(r) ? r : 3.5));
}

/**
 * "What the network sees": the 63-vector drawn as a 2D hand, z as dot size.
 * By default x is flipped for display only, so the drawing faces the same way as the mirrored
 * camera view next to it. The vector itself is not changed.
 */
export class NormalizedHandRenderer {
  private readonly xs = new Float64Array(NUM_LANDMARKS);
  private readonly ys = new Float64Array(NUM_LANDMARKS);
  private readonly zs = new Float64Array(NUM_LANDMARKS);
  private palette: Palette;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly mirrorDisplay = true,
  ) {
    this.palette = readPalette(canvas);
  }

  /**
   * @param vector the 63 normalized features, or null for the empty axes
   * @param numbered also write each landmark's index next to its dot
   */
  draw(vector: Float32Array | null, numbered = false): void {
    const prepared = prepare(this.canvas);
    if (!prepared) return;
    const { ctx, w, h } = prepared;
    const { ink, soft, bg } = this.palette;

    // Axes through the origin (the wrist).
    const [ox, oy] = normalizedToCanvas(0, 0, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = soft;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(oy) + 0.5);
    ctx.lineTo(w, Math.round(oy) + 0.5);
    ctx.moveTo(Math.round(ox) + 0.5, 0);
    ctx.lineTo(Math.round(ox) + 0.5, h);
    ctx.stroke();

    if (!vector || vector.length < NUM_LANDMARKS * 3) return;
    const sx = this.mirrorDisplay ? -1 : 1;
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      const [px, py] = normalizedToCanvas(sx * (vector[i * 3] ?? 0), vector[i * 3 + 1] ?? 0, w, h);
      this.xs[i] = px;
      this.ys[i] = py;
      this.zs[i] = vector[i * 3 + 2] ?? 0;
    }
    drawSkeleton(ctx, this.xs, this.ys, (i) => depthRadius(this.zs[i] ?? 0), {
      line: ink,
      halo: null,
      dot: ink,
      dotStroke: bg,
    });
    if (numbered) this.drawNumbers(ctx);
  }

  private drawNumbers(ctx: CanvasRenderingContext2D): void {
    const font = getComputedStyle(this.canvas).getPropertyValue('--font-mono').trim() || 'monospace';
    ctx.font = `10px ${font}`;
    ctx.textBaseline = 'middle';
    ctx.fillStyle = this.palette.dim;
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      ctx.fillText(String(i), (this.xs[i] ?? 0) + 7, (this.ys[i] ?? 0) - 7);
    }
  }

  refreshPalette(): void {
    this.palette = readPalette(this.canvas);
  }
}
