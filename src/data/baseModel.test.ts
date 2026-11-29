import { describe, expect, it } from 'vitest';
import { createDefaultModel, serializeModel } from '../engine';
import { ISL_PRESET } from './classes';
import { BASE_MODEL_ID, loadBaseModel } from './baseModel';

const ok = (text: string) => async () => ({ ok: true, text: async () => text });

describe('loadBaseModel', () => {
  it('returns null when no base model is shipped', async () => {
    expect(await loadBaseModel(async () => ({ ok: false, text: async () => '' }), '/')).toBeNull();
    expect(
      await loadBaseModel(async () => {
        throw new Error('offline');
      }, '/'),
    ).toBeNull();
  });

  it('returns null for an invalid file (e.g. an HTML fallback page)', async () => {
    expect(await loadBaseModel(ok('<!doctype html>'), '/')).toBeNull();
  });

  it('loads a valid model from the base URL', async () => {
    const json = JSON.stringify(
      serializeModel(createDefaultModel(1, 24), { classes: ISL_PRESET.map((c) => c.id) }),
    );
    let requested = '';
    const record = await loadBaseModel(async (url) => {
      requested = url;
      return { ok: true, text: async () => json };
    }, '/app/');
    expect(requested).toBe('/app/data/isl-base.json');
    expect(record?.id).toBe(BASE_MODEL_ID);
    expect(record?.json).toBe(json);
  });
});
