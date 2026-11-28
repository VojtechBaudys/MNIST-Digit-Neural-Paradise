import { describe, expect, it } from 'vitest';
import { FEATURE_LENGTH, MIDDLE_MCP, NUM_LANDMARKS, WRIST, type Landmark } from './landmarks';
import { DEFAULT_NORMALIZE_CONFIG, normalize, normalizeFrame, type NormalizeConfig } from './normalize';

/** A deterministic, asymmetric, hand-like point cloud. */
function makeHand(): Landmark[] {
  const pts: Landmark[] = [];
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    pts.push({
      x: 0.01 * i + 0.003 * ((i * 7) % 5),
      y: -0.008 * i + 0.002 * ((i * 3) % 4),
      z: 0.001 * ((i * 5) % 7),
    });
  }
  // Make wrist → middle MCP a clean, non-axis-aligned vector.
  pts[WRIST] = { x: 0.02, y: 0.05, z: -0.01 };
  pts[MIDDLE_MCP] = { x: 0.05, y: -0.03, z: 0.0 };
  return pts;
}

function transform(pts: Landmark[], f: (p: Landmark) => Landmark): Landmark[] {
  return pts.map(f);
}

function expectClose(a: Float32Array, b: Float32Array, eps = 1e-5) {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs((a[i] ?? 0) - (b[i] ?? 0))).toBeLessThan(eps);
}

function expectAllFiniteZeros(v: Float32Array) {
  expect(v).toHaveLength(FEATURE_LENGTH);
  for (const x of v) {
    expect(Number.isFinite(x)).toBe(true);
    expect(x).toBe(0);
  }
}

const at = (v: Float32Array, i: number, axis: 0 | 1 | 2) => v[i * 3 + axis] ?? NaN;

describe('normalize', () => {
  it('returns 63 finite values', () => {
    const v = normalize(makeHand(), 'Right');
    expect(v).toBeInstanceOf(Float32Array);
    expect(v).toHaveLength(63);
    for (const x of v) expect(Number.isFinite(x)).toBe(true);
  });

  it('puts the wrist at the origin and the middle MCP at distance 1', () => {
    const v = normalize(makeHand(), 'Right');
    expect(at(v, WRIST, 0)).toBe(0);
    expect(at(v, WRIST, 1)).toBe(0);
    expect(at(v, WRIST, 2)).toBe(0);
    const d = Math.hypot(at(v, MIDDLE_MCP, 0), at(v, MIDDLE_MCP, 1), at(v, MIDDLE_MCP, 2));
    expect(d).toBeCloseTo(1, 5);
  });

  it('is invariant to translation', () => {
    const hand = makeHand();
    const moved = transform(hand, (p) => ({ x: p.x + 3.2, y: p.y - 1.7, z: p.z + 0.4 }));
    expectClose(normalize(hand, 'Right'), normalize(moved, 'Right'));
  });

  it('is invariant to uniform scale', () => {
    const hand = makeHand();
    for (const k of [0.01, 2.5, 400]) {
      const scaled = transform(hand, (p) => ({ x: p.x * k, y: p.y * k, z: p.z * k }));
      expectClose(normalize(hand, 'Right'), normalize(scaled, 'Right'));
    }
  });

  it('mirrors x for a left hand by default', () => {
    const hand = makeHand();
    const right = normalize(hand, 'Right');
    const left = normalize(hand, 'Left');
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      expect(at(left, i, 0)).toBeCloseTo(-at(right, i, 0), 6);
      expect(at(left, i, 1)).toBeCloseTo(at(right, i, 1), 6);
      expect(at(left, i, 2)).toBeCloseTo(at(right, i, 2), 6);
    }
  });

  it('maps a mirrored left hand onto the matching right hand', () => {
    const right = makeHand();
    const left = transform(right, (p) => ({ x: -p.x, y: p.y, z: p.z }));
    expectClose(normalize(right, 'Right'), normalize(left, 'Left'));
  });

  it('does not mirror when mirrorLeft is off', () => {
    const hand = makeHand();
    const cfg: NormalizeConfig = { ...DEFAULT_NORMALIZE_CONFIG, mirrorLeft: false };
    expectClose(normalize(hand, 'Left', cfg), normalize(hand, 'Right', cfg));
  });

  it('keeps orientation by default', () => {
    const hand = makeHand();
    const turned = transform(hand, (p) => ({ x: -p.y, y: p.x, z: p.z })); // 90° in-plane
    const a = normalize(hand, 'Right');
    const b = normalize(turned, 'Right');
    expect(Math.abs(at(a, MIDDLE_MCP, 0) - at(b, MIDDLE_MCP, 0))).toBeGreaterThan(0.1);
  });

  it('aligns wrist → middle MCP to straight up when rotate is on', () => {
    const cfg: NormalizeConfig = { ...DEFAULT_NORMALIZE_CONFIG, rotate: true };
    const hand = makeHand();
    const v = normalize(hand, 'Right', cfg);
    const len = Math.hypot(at(v, MIDDLE_MCP, 0), at(v, MIDDLE_MCP, 1));
    expect(at(v, MIDDLE_MCP, 0)).toBeCloseTo(0, 5);
    expect(at(v, MIDDLE_MCP, 1)).toBeCloseTo(-len, 5);
    expect(at(v, MIDDLE_MCP, 1)).toBeLessThan(0);
  });

  it('makes in-plane rotations equivalent when rotate is on', () => {
    const cfg: NormalizeConfig = { ...DEFAULT_NORMALIZE_CONFIG, rotate: true };
    const hand = makeHand();
    for (const angle of [0.3, Math.PI / 2, 2.5, -1.2]) {
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const turned = transform(hand, (p) => ({ x: c * p.x - s * p.y, y: s * p.x + c * p.y, z: p.z }));
      expectClose(normalize(hand, 'Right', cfg), normalize(turned, 'Right', cfg));
    }
  });

  it('keeps the distance to the origin when rotating', () => {
    const hand = makeHand();
    const plain = normalize(hand, 'Left');
    const rotated = normalize(hand, 'Left', { ...DEFAULT_NORMALIZE_CONFIG, rotate: true });
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      const r0 = Math.hypot(at(plain, i, 0), at(plain, i, 1), at(plain, i, 2));
      const r1 = Math.hypot(at(rotated, i, 0), at(rotated, i, 1), at(rotated, i, 2));
      expect(r1).toBeCloseTo(r0, 5);
    }
  });

  it('returns zeros, not NaN, on degenerate input', () => {
    const same = Array.from({ length: NUM_LANDMARKS }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    expectAllFiniteZeros(normalize(same, 'Right'));
    expectAllFiniteZeros(normalize(same, 'Left', { ...DEFAULT_NORMALIZE_CONFIG, rotate: true }));

    const nan = makeHand();
    nan[4] = { x: NaN, y: 0, z: 0 };
    expectAllFiniteZeros(normalize(nan, 'Right'));

    const nanWrist = makeHand();
    nanWrist[WRIST] = { x: NaN, y: NaN, z: NaN };
    expectAllFiniteZeros(normalize(nanWrist, 'Right'));

    const inf = makeHand();
    inf[7] = { x: Infinity, y: 0, z: 0 };
    expectAllFiniteZeros(normalize(inf, 'Right'));

    expectAllFiniteZeros(normalize([], 'Right'));
    expectAllFiniteZeros(normalize(makeHand().slice(0, 10), 'Right'));
  });

  it('handles wrist → MCP along z only when rotating', () => {
    const hand = makeHand();
    hand[MIDDLE_MCP] = { x: hand[WRIST]!.x, y: hand[WRIST]!.y, z: hand[WRIST]!.z + 0.05 };
    const v = normalize(hand, 'Right', { ...DEFAULT_NORMALIZE_CONFIG, rotate: true });
    for (const x of v) expect(Number.isFinite(x)).toBe(true);
    expect(at(v, MIDDLE_MCP, 2)).toBeCloseTo(1, 5);
  });
});

describe('DEFAULT_NORMALIZE_CONFIG', () => {
  it('matches the plan defaults and survives a JSON round trip', () => {
    expect(DEFAULT_NORMALIZE_CONFIG).toEqual({
      version: 1,
      source: 'world',
      mirrorLeft: true,
      rotate: false,
    });
    expect(JSON.parse(JSON.stringify(DEFAULT_NORMALIZE_CONFIG))).toEqual(DEFAULT_NORMALIZE_CONFIG);
  });
});

describe('normalizeFrame', () => {
  it('uses world landmarks by default and image landmarks on request', () => {
    const world = makeHand();
    const image = transform(world, (p) => ({ x: p.y, y: p.x, z: p.z }));
    const frame = { world, image, handedness: 'Right' as const, score: 0.9 };
    expectClose(normalizeFrame(frame), normalize(world, 'Right'));
    expectClose(
      normalizeFrame(frame, { ...DEFAULT_NORMALIZE_CONFIG, source: 'image' }),
      normalize(image, 'Right'),
    );
  });
});
