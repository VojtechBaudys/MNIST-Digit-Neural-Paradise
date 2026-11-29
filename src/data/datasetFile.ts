import { base64ToFloat32, float32ToBase64 } from '../engine/serialize';
import type { ClassDef } from './classes';
import { FEATURE_LENGTH, type Dataset, type HandednessLabel, type Sample, type Session } from './types';

export const DATASET_FORMAT = 'handnet-dataset';
export const DATASET_VERSION = 1;

/**
 * Serializes a dataset to JSON. All features are packed into one base64
 * Float32 block, so the round trip is bit-exact and the file stays compact.
 */
export function encodeDataset(ds: Dataset): string {
  const packed = new Float32Array(ds.samples.length * FEATURE_LENGTH);
  ds.samples.forEach((s, i) => packed.set(s.features, i * FEATURE_LENGTH));
  return JSON.stringify({
    format: DATASET_FORMAT,
    version: DATASET_VERSION,
    featureLength: FEATURE_LENGTH,
    classes: ds.classes,
    sessions: ds.sessions,
    samples: ds.samples.map(({ id, classId, sessionId, handedness, createdAt }) => ({
      id,
      classId,
      sessionId,
      handedness,
      createdAt,
    })),
    features: float32ToBase64(packed),
  });
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const str = (o: Record<string, unknown>, k: string): string => {
  const v = o[k];
  if (typeof v !== 'string') throw new Error(`Invalid dataset file: ${k} must be a string.`);
  return v;
};
const num = (o: Record<string, unknown>, k: string): number => {
  const v = o[k];
  if (typeof v !== 'number' || !Number.isFinite(v))
    throw new Error(`Invalid dataset file: ${k} must be a number.`);
  return v;
};
const arr = (o: Record<string, unknown>, k: string): unknown[] => {
  const v = o[k];
  if (!Array.isArray(v)) throw new Error(`Invalid dataset file: ${k} must be a list.`);
  return v;
};

/** Parses and validates a dataset file. Throws an Error with a user-facing message. */
export function decodeDataset(text: string): Dataset {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error('This file is not valid JSON.');
  }
  if (!isObj(raw) || raw.format !== DATASET_FORMAT) throw new Error('This is not a handnet dataset file.');
  if (raw.version !== DATASET_VERSION)
    throw new Error(`Unsupported dataset version: ${String(raw.version)}.`);
  if (raw.featureLength !== FEATURE_LENGTH) throw new Error('Feature length does not match this app.');

  const classes: ClassDef[] = arr(raw, 'classes').map((c) => {
    if (!isObj(c)) throw new Error('Invalid dataset file: bad class.');
    return { id: str(c, 'id'), label: str(c, 'label'), builtin: c.builtin === true };
  });
  const classIds = new Set(classes.map((c) => c.id));
  const sessions: Session[] = arr(raw, 'sessions').map((s) => {
    if (!isObj(s)) throw new Error('Invalid dataset file: bad session.');
    return { id: str(s, 'id'), classId: str(s, 'classId'), createdAt: num(s, 'createdAt') };
  });
  const sessionIds = new Set(sessions.map((s) => s.id));
  const features = base64ToFloat32(str(raw, 'features'));
  const metas = arr(raw, 'samples');
  if (features.length !== metas.length * FEATURE_LENGTH) {
    throw new Error('Invalid dataset file: feature block size does not match the sample count.');
  }
  const samples: Sample[] = metas.map((m, i) => {
    if (!isObj(m)) throw new Error('Invalid dataset file: bad sample.');
    const classId = str(m, 'classId');
    const sessionId = str(m, 'sessionId');
    if (!classIds.has(classId)) throw new Error(`Invalid dataset file: unknown class ${classId}.`);
    if (!sessionIds.has(sessionId)) throw new Error(`Invalid dataset file: unknown session ${sessionId}.`);
    const handedness = str(m, 'handedness');
    if (handedness !== 'Left' && handedness !== 'Right')
      throw new Error('Invalid dataset file: bad handedness.');
    return {
      id: str(m, 'id'),
      classId,
      sessionId,
      handedness: handedness as HandednessLabel,
      createdAt: num(m, 'createdAt'),
      features: features.slice(i * FEATURE_LENGTH, (i + 1) * FEATURE_LENGTH),
    };
  });
  return { classes, sessions, samples };
}
