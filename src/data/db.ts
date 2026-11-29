import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type { ClassDef } from './classes';
import type { Dataset, LetterProgress, ModelRecord, Sample, Session } from './types';

/**
 * IndexedDB schema (PLAN.md 2.4). Everything stays in this browser; nothing is sent anywhere.
 * Bump DB_VERSION and extend `upgrade` when the schema changes.
 */
interface HandnetDB extends DBSchema {
  samples: { key: string; value: Sample; indexes: { byClass: string; bySession: string } };
  sessions: { key: string; value: Session; indexes: { byClass: string } };
  classes: { key: string; value: ClassDef & { order: number } };
  models: { key: string; value: ModelRecord };
  progress: { key: string; value: LetterProgress };
  settings: { key: string; value: unknown };
}

export const DB_NAME = 'handnet';
export const DB_VERSION = 1;

export type HandnetDb = IDBPDatabase<HandnetDB>;

let dbPromise: Promise<HandnetDb> | null = null;

export function getDb(): Promise<HandnetDb> {
  dbPromise ??= openDB<HandnetDB>(DB_NAME, DB_VERSION, {
    upgrade(db) {
      const samples = db.createObjectStore('samples', { keyPath: 'id' });
      samples.createIndex('byClass', 'classId');
      samples.createIndex('bySession', 'sessionId');
      const sessions = db.createObjectStore('sessions', { keyPath: 'id' });
      sessions.createIndex('byClass', 'classId');
      db.createObjectStore('classes', { keyPath: 'id' });
      db.createObjectStore('models', { keyPath: 'id' });
      db.createObjectStore('progress', { keyPath: 'letter' });
      db.createObjectStore('settings');
    },
  });
  return dbPromise;
}

// Classes ---------------------------------------------------------------------

export async function listClasses(): Promise<ClassDef[]> {
  const rows = await (await getDb()).getAll('classes');
  return rows.sort((a, b) => a.order - b.order).map(({ id, label, builtin }) => ({ id, label, builtin }));
}

export async function saveClasses(classes: readonly ClassDef[]): Promise<void> {
  const tx = (await getDb()).transaction('classes', 'readwrite');
  await tx.store.clear();
  await Promise.all(classes.map((c, order) => tx.store.put({ ...c, order })));
  await tx.done;
}

/** Deletes a class with all of its sessions and samples. */
export async function deleteClass(classId: string): Promise<void> {
  const db = await getDb();
  const tx = db.transaction(['classes', 'sessions', 'samples'], 'readwrite');
  await tx.objectStore('classes').delete(classId);
  for (const key of await tx.objectStore('sessions').index('byClass').getAllKeys(classId)) {
    await tx.objectStore('sessions').delete(key);
  }
  for (const key of await tx.objectStore('samples').index('byClass').getAllKeys(classId)) {
    await tx.objectStore('samples').delete(key);
  }
  await tx.done;
}

// Sessions & samples ------------------------------------------------------------

export async function addSession(session: Session, samples: readonly Sample[]): Promise<void> {
  const tx = (await getDb()).transaction(['sessions', 'samples'], 'readwrite');
  await tx.objectStore('sessions').put(session);
  await Promise.all(samples.map((s) => tx.objectStore('samples').put(s)));
  await tx.done;
}

export async function listSessions(): Promise<Session[]> {
  return (await getDb()).getAll('sessions');
}

export async function listSamples(): Promise<Sample[]> {
  return (await getDb()).getAll('samples');
}

export async function getSample(id: string): Promise<Sample | undefined> {
  return (await getDb()).get('samples', id);
}

export async function deleteSession(sessionId: string): Promise<void> {
  const tx = (await getDb()).transaction(['sessions', 'samples'], 'readwrite');
  await tx.objectStore('sessions').delete(sessionId);
  for (const key of await tx.objectStore('samples').index('bySession').getAllKeys(sessionId)) {
    await tx.objectStore('samples').delete(key);
  }
  await tx.done;
}

export async function deleteSample(id: string): Promise<void> {
  await (await getDb()).delete('samples', id);
}

/** Counts samples per class id without loading the feature vectors into the UI. */
export async function countSamplesByClass(): Promise<Map<string, number>> {
  const db = await getDb();
  const counts = new Map<string, number>();
  let cursor = await db.transaction('samples').store.index('byClass').openKeyCursor();
  while (cursor) {
    counts.set(cursor.key, (counts.get(cursor.key) ?? 0) + 1);
    cursor = await cursor.continue();
  }
  return counts;
}

// Whole dataset -----------------------------------------------------------------

export async function exportDataset(): Promise<Dataset> {
  return { classes: await listClasses(), sessions: await listSessions(), samples: await listSamples() };
}

/**
 * Imports a dataset. `replace` clears existing samples first; otherwise records are merged
 * by id (same id overwrites) and new classes are appended.
 */
export async function importDataset(ds: Dataset, mode: 'merge' | 'replace'): Promise<void> {
  const existing = mode === 'merge' ? await listClasses() : [];
  const known = new Set(existing.map((c) => c.id));
  const classes = [...existing, ...ds.classes.filter((c) => !known.has(c.id))];
  const db = await getDb();
  const tx = db.transaction(['classes', 'sessions', 'samples'], 'readwrite');
  if (mode === 'replace') {
    await Promise.all([tx.objectStore('sessions').clear(), tx.objectStore('samples').clear()]);
  }
  await tx.objectStore('classes').clear();
  await Promise.all(classes.map((c, order) => tx.objectStore('classes').put({ ...c, order })));
  await Promise.all(ds.sessions.map((s) => tx.objectStore('sessions').put(s)));
  await Promise.all(ds.samples.map((s) => tx.objectStore('samples').put(s)));
  await tx.done;
}

// Models, progress, settings ------------------------------------------------------

export async function saveModel(model: ModelRecord): Promise<void> {
  await (await getDb()).put('models', model);
}

export async function listModels(): Promise<ModelRecord[]> {
  const rows = await (await getDb()).getAll('models');
  return rows.sort((a, b) => b.createdAt - a.createdAt);
}

export async function deleteModel(id: string): Promise<void> {
  await (await getDb()).delete('models', id);
}

export async function listProgress(): Promise<LetterProgress[]> {
  return (await getDb()).getAll('progress');
}

export async function saveProgress(p: LetterProgress): Promise<void> {
  await (await getDb()).put('progress', p);
}

export async function clearProgress(): Promise<void> {
  await (await getDb()).clear('progress');
}

export async function getSetting<T>(key: string, isT: (v: unknown) => v is T): Promise<T | undefined> {
  const v = await (await getDb()).get('settings', key);
  return isT(v) ? v : undefined;
}

export async function setSetting(key: string, value: unknown): Promise<void> {
  await (await getDb()).put('settings', value, key);
}
