/**
 * Hand landmark constants and types (MediaPipe Hand Landmarker topology: 21 points).
 *
 * Handedness note: MediaPipe labels refer to the subject's own hand and assume an
 * un-mirrored image. We always pass the raw (un-mirrored) video frame to MediaPipe
 * and mirror only the on-screen display with CSS, so the labels are correct as-is:
 * a user signing with their right hand gets `'Right'`.
 */

export const WRIST = 0;
export const THUMB_CMC = 1;
export const THUMB_MCP = 2;
export const THUMB_IP = 3;
export const THUMB_TIP = 4;
export const INDEX_MCP = 5;
export const INDEX_PIP = 6;
export const INDEX_DIP = 7;
export const INDEX_TIP = 8;
export const MIDDLE_MCP = 9;
export const MIDDLE_PIP = 10;
export const MIDDLE_DIP = 11;
export const MIDDLE_TIP = 12;
export const RING_MCP = 13;
export const RING_PIP = 14;
export const RING_DIP = 15;
export const RING_TIP = 16;
export const PINKY_MCP = 17;
export const PINKY_PIP = 18;
export const PINKY_DIP = 19;
export const PINKY_TIP = 20;

export const NUM_LANDMARKS = 21;
/** 21 landmarks × (x, y, z). */
export const FEATURE_LENGTH = NUM_LANDMARKS * 3;

/** Landmark names, indexed by landmark id. */
export const LANDMARK_NAMES: readonly string[] = [
  'wrist',
  'thumb cmc',
  'thumb mcp',
  'thumb ip',
  'thumb tip',
  'index mcp',
  'index pip',
  'index dip',
  'index tip',
  'middle mcp',
  'middle pip',
  'middle dip',
  'middle tip',
  'ring mcp',
  'ring pip',
  'ring dip',
  'ring tip',
  'pinky mcp',
  'pinky pip',
  'pinky dip',
  'pinky tip',
];

/** Bone pairs for drawing the hand skeleton (same topology as MediaPipe's HAND_CONNECTIONS). */
export const HAND_CONNECTIONS: readonly (readonly [number, number])[] = [
  // Thumb
  [WRIST, THUMB_CMC],
  [THUMB_CMC, THUMB_MCP],
  [THUMB_MCP, THUMB_IP],
  [THUMB_IP, THUMB_TIP],
  // Index
  [WRIST, INDEX_MCP],
  [INDEX_MCP, INDEX_PIP],
  [INDEX_PIP, INDEX_DIP],
  [INDEX_DIP, INDEX_TIP],
  // Middle
  [MIDDLE_MCP, MIDDLE_PIP],
  [MIDDLE_PIP, MIDDLE_DIP],
  [MIDDLE_DIP, MIDDLE_TIP],
  // Ring
  [RING_MCP, RING_PIP],
  [RING_PIP, RING_DIP],
  [RING_DIP, RING_TIP],
  // Pinky
  [WRIST, PINKY_MCP],
  [PINKY_MCP, PINKY_PIP],
  [PINKY_PIP, PINKY_DIP],
  [PINKY_DIP, PINKY_TIP],
  // Palm
  [INDEX_MCP, MIDDLE_MCP],
  [MIDDLE_MCP, RING_MCP],
  [RING_MCP, PINKY_MCP],
];

export interface Landmark {
  x: number;
  y: number;
  z: number;
}

/** The subject's hand (see the handedness note at the top of this file). */
export type Handedness = 'Left' | 'Right';

/** One detected hand in one video frame. */
export interface HandFrame {
  /** Image landmarks: x and y in [0, 1] of the un-mirrored frame, z relative depth. Used for the overlay. */
  image: Landmark[];
  /** World landmarks: metres, origin near the hand centre. Primary input for `normalize`. */
  world: Landmark[];
  handedness: Handedness;
  /** Handedness confidence in [0, 1]. */
  score: number;
}
