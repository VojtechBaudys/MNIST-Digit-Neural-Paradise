import { deserializeModel } from '../engine';
import type { ModelRecord } from './types';

export const BASE_MODEL_ID = 'isl-base';
export const BASE_MODEL_PATH = 'data/isl-base.json';

/** Lower learning rate and a frozen first layer when fine-tuning the base model (PLAN M7). */
export const FINE_TUNE_DEFAULTS = { lr: 3e-4, freezeFirst: true } as const;

type FetchLike = (url: string) => Promise<{ ok: boolean; text: () => Promise<string> }>;

/**
 * Loads the pretrained ISL base model shipped with the app, if there is one. The app works
 * without it: a missing or invalid file resolves to null and the user trains their own model.
 */
export async function loadBaseModel(fetchFn: FetchLike, baseUrl: string): Promise<ModelRecord | null> {
  try {
    const res = await fetchFn(`${baseUrl}${BASE_MODEL_PATH}`);
    if (!res.ok) return null;
    const json = await res.text();
    deserializeModel(json); // validate
    return {
      id: BASE_MODEL_ID,
      name: 'ISL base model',
      json,
      createdAt: 0,
      metrics: { valAcc: null, trainAcc: null, samples: 0 },
    };
  } catch {
    return null;
  }
}
