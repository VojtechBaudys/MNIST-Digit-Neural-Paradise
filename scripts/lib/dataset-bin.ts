/**
 * Pure logic for `scripts/build-dataset.ts`: parse the JSONL written by `extract_landmarks.py`,
 * map labels to class ids, normalize with the app's own `normalize()`, drop near-duplicate
 * consecutive frames, and encode/decode the compact binary dataset ("HNDS").
 *
 * Binary layout (all numbers little-endian):
 *
 * | offset | type        | field                                                       |
 * |--------|-------------|-------------------------------------------------------------|
 * | 0      | 4 × ASCII   | magic `HNDS`                                                |
 * | 4      | uint16      | format version (1)                                          |
 * | 6      | uint16      | feature length F (63)                                       |
 * | 8      | uint32      | sample count N                                              |
 * | 12     | uint16      | class count C                                               |
 * | 14     | uint16      | signer count S                                              |
 * | 16     | uint32      | metadata length M in bytes                                  |
 * | 20     | M × UTF-8   | JSON `{ classes: string[C], signers: string[S], normalizeCfg }` |
 * | …      | 0–3 × 0x00  | padding to a multiple of 4                                  |
 * |        | N·F float32 | features, row-major, one row per sample                     |
 * |        | N uint16    | class index per sample                                      |
 * |        | N uint16    | signer index per sample                                     |
 *
 * Scripts only: nothing in `src/` imports this file.
 */
import { ISL_PRESET } from '../../src/data/classes';
import { rmsDistance } from '../../src/data/recorder';
import { FEATURE_LENGTH, NUM_LANDMARKS, type Handedness, type Landmark } from '../../src/features/landmarks';
import { DEFAULT_NORMALIZE_CONFIG, type NormalizeConfig, normalize } from '../../src/features/normalize';

export const DATASET_MAGIC = 'HNDS';
export const DATASET_VERSION = 1;
const HEADER_BYTES = 20;

/** The class list of the ISL preset: 23 static letters plus `none`, in model output order. */
export const ISL_CLASSES: readonly string[] = ISL_PRESET.map((c) => c.id);

/** One line of the extraction JSONL. */
export interface LandmarkRecord {
  file: string;
  signer: string;
  label: string;
  handedness: Handedness;
  world: Landmark[];
  image: Landmark[];
}

export interface BinDataset {
  featureLength: number;
  classes: string[];
  signers: string[];
  normalizeCfg: NormalizeConfig;
  /** N × featureLength, row-major. */
  features: Float32Array;
  /** Class index per sample. */
  labels: Uint16Array;
  /** Signer index per sample. */
  signerIdx: Uint16Array;
}

export function sampleCount(ds: BinDataset): number {
  return ds.labels.length;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function parsePoints(v: unknown, name: string): Landmark[] {
  if (!Array.isArray(v) || v.length !== NUM_LANDMARKS) {
    throw new Error(`${name} must be an array of ${NUM_LANDMARKS} points`);
  }
  return v.map((p: unknown, i) => {
    if (!Array.isArray(p) || p.length !== 3 || !p.every((n) => typeof n === 'number' && Number.isFinite(n))) {
      throw new Error(`${name}[${i}] must be [x, y, z] finite numbers`);
    }
    const [x, y, z] = p as [number, number, number];
    return { x, y, z };
  });
}

/** Parses and validates one JSONL line. Throws with a short reason on malformed input. */
export function parseRecord(line: string): LandmarkRecord {
  const v: unknown = JSON.parse(line);
  if (!isRecord(v)) throw new Error('record is not an object');
  const { file, signer, label, handedness } = v;
  if (typeof file !== 'string') throw new Error('file must be a string');
  if (typeof signer !== 'string' || signer === '') throw new Error('signer must be a non-empty string');
  if (typeof label !== 'string' || label === '') throw new Error('label must be a non-empty string');
  if (handedness !== 'Left' && handedness !== 'Right') throw new Error('handedness must be Left or Right');
  return {
    file,
    signer,
    label,
    handedness,
    world: parsePoints(v.world, 'world'),
    image: parsePoints(v.image, 'image'),
  };
}

/**
 * Maps a dataset label to a class index, or -1 if it is not a class. Single letters are
 * case-insensitive (`a` → `A`); `none` is matched case-insensitively too.
 */
export function classIndex(label: string, classes: readonly string[] = ISL_CLASSES): number {
  const t = label.trim();
  const id = t.length === 1 ? t.toUpperCase() : t.toLowerCase() === 'none' ? 'none' : t;
  return classes.indexOf(id);
}

export interface Candidate {
  /** Dedupe group, e.g. `${signer}\u0000${label}`. */
  key: string;
  features: Float32Array;
}

/**
 * Indices of the candidates to keep. Within each group (in input order) a frame is dropped
 * when its RMS distance to the group's last kept frame is below `threshold`.
 * A threshold of 0 or less keeps everything.
 */
export function dedupeConsecutive(items: readonly Candidate[], threshold: number): number[] {
  const lastKept = new Map<string, Float32Array>();
  const keep: number[] = [];
  items.forEach((item, i) => {
    const prev = lastKept.get(item.key);
    if (threshold > 0 && prev && rmsDistance(prev, item.features) < threshold) return;
    lastKept.set(item.key, item.features);
    keep.push(i);
  });
  return keep;
}

export interface BuildOptions {
  /** RMS distance below which a consecutive frame of the same (signer, label) is dropped. */
  dedupeThreshold: number;
  classes?: readonly string[];
  normalizeCfg?: NormalizeConfig;
}

export interface BuildStats {
  records: number;
  kept: number;
  unknownLabel: number;
  degenerate: number;
  duplicates: number;
  /** Count per unknown label, to spot mapping mistakes. */
  unknownLabels: Record<string, number>;
  perClass: Record<string, number>;
  perSigner: Record<string, number>;
}

function isAllZero(v: Float32Array): boolean {
  for (let i = 0; i < v.length; i++) if (v[i] !== 0) return false;
  return true;
}

/**
 * Builds the dataset from parsed records: maps labels (unknown ones are skipped and counted),
 * normalizes the world landmarks with the app's `normalize()`, drops degenerate hands and
 * near-duplicate consecutive frames. Signers are listed in order of first appearance.
 */
export function buildDataset(
  records: Iterable<LandmarkRecord>,
  options: BuildOptions,
): { dataset: BinDataset; stats: BuildStats } {
  const classes = [...(options.classes ?? ISL_CLASSES)];
  const cfg: NormalizeConfig = { ...(options.normalizeCfg ?? DEFAULT_NORMALIZE_CONFIG) };
  const stats: BuildStats = {
    records: 0,
    kept: 0,
    unknownLabel: 0,
    degenerate: 0,
    duplicates: 0,
    unknownLabels: {},
    perClass: {},
    perSigner: {},
  };
  const candidates: (Candidate & { label: number; signer: string })[] = [];
  for (const r of records) {
    stats.records++;
    const label = classIndex(r.label, classes);
    if (label < 0) {
      stats.unknownLabel++;
      stats.unknownLabels[r.label] = (stats.unknownLabels[r.label] ?? 0) + 1;
      continue;
    }
    const features = normalize(cfg.source === 'world' ? r.world : r.image, r.handedness, cfg);
    if (isAllZero(features)) {
      stats.degenerate++;
      continue;
    }
    candidates.push({ key: `${r.signer}\u0000${label}`, features, label, signer: r.signer });
  }

  const keep = dedupeConsecutive(candidates, options.dedupeThreshold);
  stats.duplicates = candidates.length - keep.length;
  stats.kept = keep.length;

  const signers: string[] = [];
  const signerIndex = new Map<string, number>();
  const n = keep.length;
  const features = new Float32Array(n * FEATURE_LENGTH);
  const labels = new Uint16Array(n);
  const signerIdx = new Uint16Array(n);
  keep.forEach((ci, row) => {
    const c = candidates[ci];
    if (!c) return;
    let s = signerIndex.get(c.signer);
    if (s === undefined) {
      s = signers.length;
      signers.push(c.signer);
      signerIndex.set(c.signer, s);
    }
    features.set(c.features, row * FEATURE_LENGTH);
    labels[row] = c.label;
    signerIdx[row] = s;
    const cls = classes[c.label] ?? String(c.label);
    stats.perClass[cls] = (stats.perClass[cls] ?? 0) + 1;
    stats.perSigner[c.signer] = (stats.perSigner[c.signer] ?? 0) + 1;
  });

  return {
    dataset: {
      featureLength: FEATURE_LENGTH,
      classes,
      signers,
      normalizeCfg: cfg,
      features,
      labels,
      signerIdx,
    },
    stats,
  };
}

function checkDataset(ds: BinDataset): void {
  const n = ds.labels.length;
  if (ds.signerIdx.length !== n) throw new Error('dataset: labels and signers differ in length');
  if (ds.features.length !== n * ds.featureLength) throw new Error('dataset: feature length mismatch');
  if (ds.classes.length > 0xffff || ds.signers.length > 0xffff)
    throw new Error('dataset: too many classes or signers');
  for (let i = 0; i < n; i++) {
    if ((ds.labels[i] ?? 0) >= ds.classes.length) throw new Error(`dataset: label out of range at ${i}`);
    if ((ds.signerIdx[i] ?? 0) >= ds.signers.length) throw new Error(`dataset: signer out of range at ${i}`);
  }
}

/** Encodes the dataset into the binary layout described at the top of this file. */
export function encodeDataset(ds: BinDataset): Uint8Array {
  checkDataset(ds);
  const n = ds.labels.length;
  const meta = new TextEncoder().encode(
    JSON.stringify({ classes: ds.classes, signers: ds.signers, normalizeCfg: ds.normalizeCfg }),
  );
  const featOffset = Math.ceil((HEADER_BYTES + meta.length) / 4) * 4;
  const labelOffset = featOffset + ds.features.length * 4;
  const signerOffset = labelOffset + n * 2;
  const bytes = new Uint8Array(signerOffset + n * 2);
  const view = new DataView(bytes.buffer);

  for (let i = 0; i < 4; i++) bytes[i] = DATASET_MAGIC.charCodeAt(i);
  view.setUint16(4, DATASET_VERSION, true);
  view.setUint16(6, ds.featureLength, true);
  view.setUint32(8, n, true);
  view.setUint16(12, ds.classes.length, true);
  view.setUint16(14, ds.signers.length, true);
  view.setUint32(16, meta.length, true);
  bytes.set(meta, HEADER_BYTES);
  for (let i = 0; i < ds.features.length; i++) view.setFloat32(featOffset + i * 4, ds.features[i] ?? 0, true);
  for (let i = 0; i < n; i++) {
    view.setUint16(labelOffset + i * 2, ds.labels[i] ?? 0, true);
    view.setUint16(signerOffset + i * 2, ds.signerIdx[i] ?? 0, true);
  }
  return bytes;
}

function isStringArray(v: unknown): v is string[] {
  return Array.isArray(v) && v.every((s) => typeof s === 'string');
}

function parseNormalizeConfig(v: unknown): NormalizeConfig {
  if (
    !isRecord(v) ||
    v.version !== 1 ||
    (v.source !== 'world' && v.source !== 'image') ||
    typeof v.mirrorLeft !== 'boolean' ||
    typeof v.rotate !== 'boolean'
  ) {
    throw new Error('dataset: invalid normalizeCfg');
  }
  return { version: 1, source: v.source, mirrorLeft: v.mirrorLeft, rotate: v.rotate };
}

/** Decodes and validates a binary dataset. Throws on anything malformed. */
export function decodeDataset(bytes: Uint8Array): BinDataset {
  if (bytes.length < HEADER_BYTES) throw new Error('dataset: file too short');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== DATASET_MAGIC) throw new Error('dataset: not an HNDS file');
  const version = view.getUint16(4, true);
  if (version !== DATASET_VERSION) throw new Error(`dataset: unsupported version ${version}`);
  const featureLength = view.getUint16(6, true);
  const n = view.getUint32(8, true);
  const classCount = view.getUint16(12, true);
  const signerCount = view.getUint16(14, true);
  const metaLength = view.getUint32(16, true);
  const featOffset = Math.ceil((HEADER_BYTES + metaLength) / 4) * 4;
  const labelOffset = featOffset + n * featureLength * 4;
  const signerOffset = labelOffset + n * 2;
  if (bytes.length !== signerOffset + n * 2) throw new Error('dataset: unexpected file length');

  const meta: unknown = JSON.parse(
    new TextDecoder().decode(bytes.subarray(HEADER_BYTES, HEADER_BYTES + metaLength)),
  );
  if (!isRecord(meta) || !isStringArray(meta.classes) || !isStringArray(meta.signers)) {
    throw new Error('dataset: invalid metadata');
  }
  if (meta.classes.length !== classCount || meta.signers.length !== signerCount) {
    throw new Error('dataset: metadata counts do not match the header');
  }

  const features = new Float32Array(n * featureLength);
  for (let i = 0; i < features.length; i++) features[i] = view.getFloat32(featOffset + i * 4, true);
  const labels = new Uint16Array(n);
  const signerIdx = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    labels[i] = view.getUint16(labelOffset + i * 2, true);
    signerIdx[i] = view.getUint16(signerOffset + i * 2, true);
  }
  const ds: BinDataset = {
    featureLength,
    classes: meta.classes,
    signers: meta.signers,
    normalizeCfg: parseNormalizeConfig(meta.normalizeCfg),
    features,
    labels,
    signerIdx,
  };
  checkDataset(ds);
  return ds;
}
