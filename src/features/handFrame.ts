import type { HandFrame, Handedness, Landmark } from './landmarks';
import { NUM_LANDMARKS } from './landmarks';

/** The parts of MediaPipe's HandLandmarkerResult we read (structural, so tests need no MediaPipe). */
export interface HandLandmarkerResultLike {
  landmarks: readonly (readonly Landmark[])[];
  worldLandmarks: readonly (readonly Landmark[])[];
  handedness: readonly (readonly { categoryName: string; score: number }[])[];
}

function copyPoints(points: readonly Landmark[] | undefined): Landmark[] | null {
  if (!points || points.length < NUM_LANDMARKS) return null;
  const out: Landmark[] = [];
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const p = points[i];
    if (!p) return null;
    // Copy x, y, z only: drops visibility/presence and detaches from MediaPipe's objects.
    out.push({ x: p.x, y: p.y, z: p.z });
  }
  return out;
}

function toHandedness(label: string | undefined): Handedness | null {
  if (label === 'Left' || label === 'Right') return label;
  return null;
}

/**
 * Map a HandLandmarker result to the first detected hand, or null if there is none.
 * Handedness is passed through unchanged: we feed MediaPipe the un-mirrored frame, so its
 * labels already name the subject's hand (see landmarks.ts).
 */
export function toHandFrame(result: HandLandmarkerResultLike): HandFrame | null {
  const image = copyPoints(result.landmarks[0]);
  const world = copyPoints(result.worldLandmarks[0]);
  const category = result.handedness[0]?.[0];
  const handedness = toHandedness(category?.categoryName);
  if (!image || !world || !category || !handedness) return null;
  return { image, world, handedness, score: category.score };
}
