/** Mean luma (Rec. 601, 0–255) of RGBA pixel data. */
export function meanLuma(rgba: ArrayLike<number>): number {
  const n = Math.floor(rgba.length / 4);
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n * 4; i += 4) {
    sum += 0.299 * (rgba[i] ?? 0) + 0.587 * (rgba[i + 1] ?? 0) + 0.114 * (rgba[i + 2] ?? 0);
  }
  return sum / n;
}

/** Below this mean luma the picture counts as too dark for reliable hand tracking. */
export const LOW_LIGHT_LUMA = 50;

const SAMPLE_W = 32;
const SAMPLE_H = 24;
let scratch: HTMLCanvasElement | null = null;

/** Samples the current video frame at 32×24 and returns its mean luma, or null if unavailable. */
export function videoLuma(video: HTMLVideoElement): number | null {
  if (video.readyState < 2 || video.videoWidth === 0) return null;
  scratch ??= document.createElement('canvas');
  scratch.width = SAMPLE_W;
  scratch.height = SAMPLE_H;
  const ctx = scratch.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, SAMPLE_W, SAMPLE_H);
  return meanLuma(ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data);
}
