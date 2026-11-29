/**
 * Synthetic data for the pipeline tests: fake hands shaped like extraction output and
 * separable feature clusters. No real dataset is needed (or allowed) to test the scripts.
 */
import { Rng } from '../../src/engine/index';
import { NUM_LANDMARKS, type Handedness, type Landmark } from '../../src/features/landmarks';
import { DEFAULT_NORMALIZE_CONFIG } from '../../src/features/normalize';
import type { BinDataset, LandmarkRecord } from './dataset-bin';

export interface SyntheticOptions {
  signers: string[];
  labels: string[];
  framesPerLabel: number;
  /** Std of the per-frame jitter in metres. */
  noise?: number;
  /** Std of the per-signer offset added to every class prototype, in metres. */
  signerShift?: number;
  seed?: number;
}

function jitter(points: readonly Landmark[], rng: Rng, std: number): Landmark[] {
  return points.map((p) => ({
    x: p.x + rng.gaussian() * std,
    y: p.y + rng.gaussian() * std,
    z: p.z + rng.gaussian() * std,
  }));
}

/**
 * Landmark records shaped like `extract_landmarks.py` output: one prototype hand per label
 * (world coordinates around 0.1 m), shifted per signer and jittered per frame.
 */
export function syntheticRecords(opts: SyntheticOptions): LandmarkRecord[] {
  const rng = new Rng(opts.seed ?? 1);
  const noise = opts.noise ?? 0.002;
  const shift = opts.signerShift ?? 0.004;
  const prototypes = opts.labels.map(() =>
    Array.from({ length: NUM_LANDMARKS }, (_, i) => ({
      x: i === 0 ? 0 : rng.gaussian() * 0.05,
      y: i === 0 ? 0 : -0.02 - rng.next() * 0.08,
      z: i === 0 ? 0 : rng.gaussian() * 0.02,
    })),
  );
  const records: LandmarkRecord[] = [];
  opts.signers.forEach((signer, si) => {
    const handedness: Handedness = si % 2 === 0 ? 'Right' : 'Left';
    opts.labels.forEach((label, li) => {
      const proto = prototypes[li] ?? [];
      const signerProto = jitter(proto, rng, shift).map((p) => ({
        // Left hands are mirrored in x, so normalize() mirrors them back.
        x: handedness === 'Left' ? -p.x : p.x,
        y: p.y,
        z: p.z,
      }));
      for (let f = 0; f < opts.framesPerLabel; f++) {
        const world = jitter(signerProto, rng, noise);
        records.push({
          file: `${signer}/${label}/${String(f).padStart(4, '0')}.jpg`,
          signer,
          label,
          handedness,
          world,
          image: world.map((p) => ({ x: 0.5 + p.x, y: 0.5 + p.y, z: p.z })),
        });
      }
    });
  });
  return records;
}

/**
 * A feature-space dataset: `classes.length` Gaussian clusters in `featureLength` dimensions,
 * each signer adding its own small offset. Separable for a small MLP.
 */
export function syntheticClusters(opts: {
  signers: string[];
  classes: string[];
  perClass: number;
  featureLength?: number;
  seed?: number;
}): BinDataset {
  const F = opts.featureLength ?? 63;
  const rng = new Rng(opts.seed ?? 7);
  const centres = opts.classes.map(() => Float32Array.from({ length: F }, () => rng.gaussian() * 2));
  const n = opts.signers.length * opts.classes.length * opts.perClass;
  const features = new Float32Array(n * F);
  const labels = new Uint16Array(n);
  const signerIdx = new Uint16Array(n);
  let row = 0;
  opts.signers.forEach((_, s) => {
    const offset = Float32Array.from({ length: F }, () => rng.gaussian() * 0.3);
    centres.forEach((centre, c) => {
      for (let k = 0; k < opts.perClass; k++, row++) {
        for (let j = 0; j < F; j++) {
          features[row * F + j] = (centre[j] ?? 0) + (offset[j] ?? 0) + rng.gaussian() * 0.3;
        }
        labels[row] = c;
        signerIdx[row] = s;
      }
    });
  });
  return {
    featureLength: F,
    classes: [...opts.classes],
    signers: [...opts.signers],
    normalizeCfg: { ...DEFAULT_NORMALIZE_CONFIG },
    features,
    labels,
    signerIdx,
  };
}
