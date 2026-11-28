import { describe, expect, it } from 'vitest';
import { toHandFrame, type HandLandmarkerResultLike } from './handFrame';

const pts = (offset: number) =>
  Array.from({ length: 21 }, (_, i) => ({ x: i + offset, y: 2 * i, z: i / 4, visibility: 0.5 }));

function result(overrides: Partial<HandLandmarkerResultLike> = {}): HandLandmarkerResultLike {
  return {
    landmarks: [pts(0)],
    worldLandmarks: [pts(100)],
    handedness: [[{ categoryName: 'Left', score: 0.93 }]],
    ...overrides,
  };
}

describe('toHandFrame', () => {
  it('maps the first hand', () => {
    const frame = toHandFrame(result());
    expect(frame).not.toBeNull();
    expect(frame?.handedness).toBe('Left');
    expect(frame?.score).toBe(0.93);
    expect(frame?.image).toHaveLength(21);
    expect(frame?.world).toHaveLength(21);
    expect(frame?.image[4]).toEqual({ x: 4, y: 8, z: 1 });
    expect(frame?.world[0]).toEqual({ x: 100, y: 0, z: 0 });
  });

  it('copies only x, y and z', () => {
    const frame = toHandFrame(result());
    expect(Object.keys(frame?.image[0] ?? {})).toEqual(['x', 'y', 'z']);
  });

  it('keeps the handedness label as reported', () => {
    const frame = toHandFrame(result({ handedness: [[{ categoryName: 'Right', score: 0.6 }]] }));
    expect(frame?.handedness).toBe('Right');
  });

  it('returns null when no hand is detected', () => {
    expect(toHandFrame({ landmarks: [], worldLandmarks: [], handedness: [] })).toBeNull();
  });

  it('returns null on incomplete or unknown data', () => {
    expect(toHandFrame(result({ landmarks: [pts(0).slice(0, 20)] }))).toBeNull();
    expect(toHandFrame(result({ worldLandmarks: [] }))).toBeNull();
    expect(toHandFrame(result({ handedness: [[]] }))).toBeNull();
    expect(toHandFrame(result({ handedness: [[{ categoryName: 'Both', score: 1 }]] }))).toBeNull();
  });
});
