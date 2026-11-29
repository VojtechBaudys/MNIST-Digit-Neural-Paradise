import { create } from 'zustand';
import { deserializeModel, type Sequential } from '../engine';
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

export const useModels = create<ModelsState>((set, get) => ({
  models: [],
  active: null,
  loaded: false,
  error: null,
  async load() {
    const models = await db.listModels();
    const activeId = await db.getSetting(ACTIVE_KEY, isString);
    const record = models.find((m) => m.id === activeId) ?? null;
    let active: ActiveModel | null = null;
    try {
      active = record ? toActive(record) : null;
    } catch (e) {
      set({ error: e instanceof Error ? e.message : String(e) });
    }
    set({ models, active, loaded: true });
  },
  async save(name, json, metrics) {
    const record: ModelRecord = { id: newId(), name, json, createdAt: Date.now(), metrics };
    await db.saveModel(record);
    await db.setSetting(ACTIVE_KEY, record.id);
    set({ models: await db.listModels(), active: toActive(record), error: null });
    return record;
  },
  async activate(id) {
    const record = get().models.find((m) => m.id === id);
    if (!record) return;
    await db.setSetting(ACTIVE_KEY, id);
    set({ active: toActive(record) });
  },
  async remove(id) {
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
