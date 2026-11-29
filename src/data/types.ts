import type { ClassDef } from './classes';

export type HandednessLabel = 'Left' | 'Right';

/** One recorded frame: the normalized 63-number feature vector and its label. */
export interface Sample {
  id: string;
  classId: string;
  features: Float32Array;
  sessionId: string;
  handedness: HandednessLabel;
  createdAt: number;
}

/** One hold-to-record run. Validation splits by session, never by frame. */
export interface Session {
  id: string;
  classId: string;
  createdAt: number;
}

export interface ModelRecord {
  id: string;
  name: string;
  /** Serialized model (engine/serialize format). */
  json: string;
  createdAt: number;
  metrics: { valAcc: number | null; trainAcc: number | null; samples: number };
}

export interface LetterProgress {
  letter: string;
  attempts: number;
  passes: number;
  lastSeen: number;
}

export interface Dataset {
  classes: ClassDef[];
  sessions: Session[];
  samples: Sample[];
}

export const FEATURE_LENGTH = 63;

export function newId(): string {
  return globalThis.crypto.randomUUID();
}
