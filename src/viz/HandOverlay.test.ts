import { describe, expect, it } from 'vitest';
import { coverTransform, depthRadius, normalizedToCanvas } from './HandOverlay';

describe('coverTransform', () => {
  it('is the identity for a same-size box', () => {
    expect(coverTransform(640, 480, 640, 480)).toEqual({ scale: 1, dx: 0, dy: 0 });
  });

  it('scales up and crops the overflowing axis, centred', () => {
    // 16:9 source in a 4:3 box: height fits, width is cropped equally on both sides.
    const t = coverTransform(1280, 720, 640, 480);
    expect(t.scale).toBeCloseTo(480 / 720, 9);
    expect(t.dy).toBeCloseTo(0, 9);
    expect(t.dx).toBeCloseTo((640 - 1280 * t.scale) / 2, 9);
    expect(t.dx).toBeLessThan(0);
  });

  it('survives an unknown source size', () => {
    expect(coverTransform(0, 0, 100, 100)).toEqual({ scale: 1, dx: 0, dy: 0 });
  });
});

describe('normalizedToCanvas', () => {
  it('uses a fixed scale with fingers above the wrist', () => {
    const [wx, wy] = normalizedToCanvas(0, 0, 200, 200);
    const [mx, my] = normalizedToCanvas(0, -1, 200, 200);
    expect(wx).toBe(100);
    expect(mx).toBe(100);
    expect(my).toBeLessThan(wy);
    expect(wy - my).toBeCloseTo(200 / 4.4, 9);
  });

  it('keeps the hand inside the canvas for typical extents', () => {
    for (const [x, y] of [
      [-1.2, 0.3],
      [1.2, -2.4],
    ] as const) {
      const [px, py] = normalizedToCanvas(x, y, 240, 240);
      expect(px).toBeGreaterThanOrEqual(0);
      expect(px).toBeLessThanOrEqual(240);
      expect(py).toBeGreaterThanOrEqual(0);
      expect(py).toBeLessThanOrEqual(240);
    }
  });
});

describe('depthRadius', () => {
  it('draws nearer points larger, within bounds', () => {
    expect(depthRadius(-0.3)).toBeGreaterThan(depthRadius(0.3));
    expect(depthRadius(-100)).toBe(7);
    expect(depthRadius(100)).toBe(1.5);
    expect(depthRadius(NaN)).toBe(3.5);
  });
});
