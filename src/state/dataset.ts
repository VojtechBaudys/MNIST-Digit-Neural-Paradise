import { create } from 'zustand';
import { ISL_PRESET, makeCustomClass, type ClassDef } from '../data/classes';
import * as db from '../data/db';
import { decodeDataset, encodeDataset } from '../data/datasetFile';
import { newId, type HandednessLabel, type Sample, type Session } from '../data/types';

export interface SessionSummary extends Session {
  count: number;
}

interface DatasetState {
  loaded: boolean;
  classes: ClassDef[];
  counts: Record<string, number>;
  sessions: SessionSummary[];
  error: string | null;
  load: () => Promise<void>;
  addCustomClass: (name: string) => Promise<string | null>;
  deleteClass: (id: string) => Promise<void>;
  saveSession: (
    classId: string,
    frames: readonly { features: Float32Array; handedness: HandednessLabel }[],
  ) => Promise<void>;
  deleteSession: (id: string) => Promise<void>;
  exportFile: () => Promise<string>;
  importFile: (text: string, mode: 'merge' | 'replace') => Promise<void>;
}

async function readAll(): Promise<Pick<DatasetState, 'classes' | 'counts' | 'sessions'>> {
  let classes = await db.listClasses();
  if (classes.length === 0) {
    classes = [...ISL_PRESET];
    await db.saveClasses(classes);
  }
  const [sessions, samples] = await Promise.all([db.listSessions(), db.listSamples()]);
  const counts: Record<string, number> = {};
  const perSession = new Map<string, number>();
  for (const s of samples) {
    counts[s.classId] = (counts[s.classId] ?? 0) + 1;
    perSession.set(s.sessionId, (perSession.get(s.sessionId) ?? 0) + 1);
  }
  return {
    classes,
    counts,
    sessions: sessions
      .map((s) => ({ ...s, count: perSession.get(s.id) ?? 0 }))
      .sort((a, b) => b.createdAt - a.createdAt),
  };
}

export const useDataset = create<DatasetState>((set, get) => {
  const refresh = async () => set({ ...(await readAll()), loaded: true, error: null });
  const guard = async (fn: () => Promise<void>) => {
    try {
      await fn();
      await refresh();
    } catch (e) {
      set({ error: e instanceof Error ? e.message : String(e) });
      throw e;
    }
  };
  return {
    loaded: false,
    classes: [],
    counts: {},
    sessions: [],
    error: null,
    load: () => guard(async () => {}),
    async addCustomClass(name) {
      const result = makeCustomClass(name, get().classes);
      if (typeof result === 'string') return result;
      await guard(() => db.saveClasses([...get().classes, result]));
      return null;
    },
    deleteClass: (id) => guard(() => db.deleteClass(id)),
    saveSession: (classId, frames) =>
      guard(async () => {
        if (frames.length === 0) return;
        const session: Session = { id: newId(), classId, createdAt: Date.now() };
        const samples: Sample[] = frames.map((f, i) => ({
          id: newId(),
          classId,
          sessionId: session.id,
          handedness: f.handedness,
          createdAt: session.createdAt + i,
          features: f.features,
        }));
        await db.addSession(session, samples);
      }),
    deleteSession: (id) => guard(() => db.deleteSession(id)),
    exportFile: async () => encodeDataset(await db.exportDataset()),
    importFile: (text, mode) => guard(() => db.importDataset(decodeDataset(text), mode)),
  };
});
