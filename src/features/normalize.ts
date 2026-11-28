import { FEATURE_LENGTH, MIDDLE_MCP, NUM_LANDMARKS, WRIST } from './landmarks';
import type { HandFrame, Handedness, Landmark } from './landmarks';

/**
 * How a hand is turned into the 63 network inputs. Stored in the model file, so it must stay
 * JSON-serializable: a model must be fed exactly the features it was trained on.
 */
export interface NormalizeConfig {
  /** Bump when the feature layout or the steps below change. */
  version: 1;
  /** Which MediaPipe landmarks feed the network. World landmarks are metric and hand-centred. */
  source: 'world' | 'image';
  /** Mirror x for left hands, so one model serves both hands. */
  mirrorLeft: boolean;
  /**
   * Rotate in the x–y plane so wrist → middle-finger MCP points straight up (−y, because
   * MediaPipe's y axis grows downward). Off by default: several ISL letters share a handshape
   * and differ only in orientation, so rotation is signal.
   */
  rotate: boolean;
}

export const DEFAULT_NORMALIZE_CONFIG: Readonly<NormalizeConfig> = Object.freeze({
  version: 1,
  source: 'world',
  mirrorLeft: true,
  rotate: false,
});

const EPS = 1e-9;

/**
 * Normalize 21 landmarks into a Float32Array(63), laid out [x0, y0, z0, x1, y1, z1, …]:
 * 1. translate so the wrist (0) is the origin,
 * 2. scale so |wrist → middle-finger MCP (9)| = 1,
 * 3. mirror x if the hand is left and `cfg.mirrorLeft`,
 * 4. optionally rotate in-plane (`cfg.rotate`).
 *
 * Degenerate input (missing points, NaN, all points equal) returns 63 zeros, never NaN.
 */
export function normalize(
  landmarks: readonly Landmark[],
  handedness: Handedness,
  cfg: NormalizeConfig = DEFAULT_NORMALIZE_CONFIG,
): Float32Array {
  const out = new Float32Array(FEATURE_LENGTH);
  if (landmarks.length < NUM_LANDMARKS) return out;

  const wrist = landmarks[WRIST];
  const mcp = landmarks[MIDDLE_MCP];
  if (!wrist || !mcp) return out;

  // Wrist → middle MCP vector before scaling.
  const rx = mcp.x - wrist.x;
  const ry = mcp.y - wrist.y;
  const rz = mcp.z - wrist.z;
  const scale = Math.hypot(rx, ry, rz);
  if (!Number.isFinite(scale) || scale < EPS) return out;

  const sx = cfg.mirrorLeft && handedness === 'Left' ? -1 : 1;

  // In-plane rotation that maps the (mirrored) wrist → MCP direction onto (0, −1).
  let cos = 1;
  let sin = 0;
  if (cfg.rotate) {
    const dx = (sx * rx) / scale;
    const dy = ry / scale;
    const len = Math.hypot(dx, dy);
    if (len > EPS) {
      // Angle of (dx, dy) is a; target angle is −π/2; rotate by θ = −π/2 − a.
      const ux = dx / len;
      const uy = dy / len;
      cos = -uy;
      sin = -ux;
    }
  }

  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const p = landmarks[i];
    if (!p) return out.fill(0);
    const x = (sx * (p.x - wrist.x)) / scale;
    const y = (p.y - wrist.y) / scale;
    const z = (p.z - wrist.z) / scale;
    const o = i * 3;
    out[o] = cos * x - sin * y;
    out[o + 1] = sin * x + cos * y;
    out[o + 2] = z;
  }

  for (let i = 0; i < FEATURE_LENGTH; i++) {
    if (!Number.isFinite(out[i] ?? NaN)) return out.fill(0);
  }
  return out;
}

/** Normalize a detected hand, picking world or image landmarks according to `cfg.source`. */
export function normalizeFrame(
  frame: HandFrame,
  cfg: NormalizeConfig = DEFAULT_NORMALIZE_CONFIG,
): Float32Array {
  return normalize(cfg.source === 'world' ? frame.world : frame.image, frame.handedness, cfg);
}
