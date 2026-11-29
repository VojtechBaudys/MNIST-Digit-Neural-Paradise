import { create } from 'zustand';
import { deserializeModel, type Sequential } from '../engine';
import { BASE_MODEL_ID, loadBaseModel } from '../data/baseModel';
import * as db from '../data/db';
import { newId, type ModelRecord } from '../data/types';

const ACTIVE_KEY = 'activeModelId';
const isString = (v: unknown): v is string => typeof v === 'string';

export interface ActiveModel {
  id: string;
  name: string;
  model: Sequential;
  classes: string[];
}

interface ModelsState {
  models: ModelRecord[];
  /** The pretrained ISL base model shipped with the app, or null (none is shipped yet). */
  base: ModelRecord | null;
  active: ActiveModel | null;
  loaded: boolean;
  error: string | null;
  load: () => Promise<void>;
  save: (name: string, json: string, metrics: ModelRecord['metrics']) => Promise<ModelRecord>;
  activate: (id: string) => Promise<void>;
  remove: (id: string) => Promise<void>;
  importFile: (text: string, name: string) => Promise<void>;
}

function toActive(record: ModelRecord): ActiveModel {
  const loaded = deserializeModel(record.json);
  return { id: record.id, name: record.name, model: loaded.model, classes: loaded.classes };
}

const findRecord = (s: Pick<ModelsState, 'models' | 'base'>, id: string) =>
  id === BASE_MODEL_ID ? s.base : (s.models.find((m) => m.id === id) ?? null);

export const useModels = create<ModelsState>((set, get) => ({
  models: [],
  base: null,
  active: null,
  loaded: false,
  error: null,
  async load() {
    const [models, activeId, base] = await Promise.all([
      db.listModels(),
      db.getSetting(ACTIVE_KEY, isString),
      loadBaseModel((url) => fetch(url), import.meta.env.BASE_URL),
    ]);
    // Without a chosen model, the base model (if shipped) is used out of the box.
    const record = (activeId ? findRecord({ models, base }, activeId) : null) ?? (activeId ? null : base);
    let active: ActiveModel | null = null;
    try {
      active = record ? toActive(record) : null;
    } catch (e) {
      set({ error: e instanceof Error ? e.message : String(e) });
    }
    set({ models, base, active, loaded: true });
  },
  async save(name, json, metrics) {
    const record: ModelRecord = { id: newId(), name, json, createdAt: Date.now(), metrics };
    await db.saveModel(record);
    await db.setSetting(ACTIVE_KEY, record.id);
    set({ models: await db.listModels(), active: toActive(record), error: null });
    return record;
  },
  async activate(id) {
    const record = findRecord(get(), id);
    if (!record) return;
    await db.setSetting(ACTIVE_KEY, id);
    set({ active: toActive(record) });
  },
  async remove(id) {
    if (id === BASE_MODEL_ID) return;
    await db.deleteModel(id);
    const active = get().active?.id === id ? null : get().active;
    if (!active) await db.setSetting(ACTIVE_KEY, null);
    set({ models: await db.listModels(), active });
  },
  async importFile(text, name) {
    try {
      deserializeModel(text); // validate before storing
    } catch (e) {
      throw new Error(`This is not a valid model file. ${e instanceof Error ? e.message : ''}`.trim(), {
        cause: e,
      });
    }
    await get().save(name, text, { valAcc: null, trainAcc: null, samples: 0 });
  },
}));
