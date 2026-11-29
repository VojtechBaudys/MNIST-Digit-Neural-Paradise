import { Sequential, serializeModel } from '../src/engine';
import { encodeDataset } from '../src/data/datasetFile';
import type { Dataset } from '../src/data/types';

/** Deterministic PRNG for fixtures (mulberry32). */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * A synthetic, separable dataset: `classIds.length` classes with `sessions` recording sessions each.
 * Every class has its own random 63-d centre; sessions add a small offset, frames add noise.
 */
export function syntheticDataset(classIds: string[], sessions = 4, frames = 25, seed = 7): Dataset {
  const r = rng(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
  const ds: Dataset = {
    classes: classIds.map((id) => ({ id, label: id, builtin: true })),
    sessions: [],
    samples: [],
  };
  let t = 1_700_000_000_000;
  for (const classId of classIds) {
    const centre = Array.from({ length: 63 }, gauss);
    for (let s = 0; s < sessions; s++) {
      const sessionId = `${classId}-s${s}`;
      ds.sessions.push({ id: sessionId, classId, createdAt: t++ });
      const offset = Array.from({ length: 63 }, () => gauss() * 0.2);
      for (let f = 0; f < frames; f++) {
        ds.samples.push({
          id: `${sessionId}-f${f}`,
          classId,
          sessionId,
          handedness: 'Right',
          createdAt: t++,
          features: Float32Array.from(centre, (c, i) => c + offset[i]! + gauss() * 0.1),
        });
      }
    }
  }
  return ds;
}

export const datasetFile = (ds: Dataset) => ({
  name: 'synthetic.json',
  mimeType: 'application/json',
  buffer: Buffer.from(encodeDataset(ds)),
});

/** An untrained model file for `classes`, as exported from the Train screen. */
export function modelFile(name: string, classes: string[], seed = 1) {
  const model = new Sequential(
    {
      inputs: 63,
      layers: [
        { units: 16, activation: 'relu' },
        { units: classes.length, activation: 'linear' },
      ],
    },
    seed,
  );
  return {
    name: `${name}.json`,
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(serializeModel(model, { classes }))),
  };
}
