import { create } from 'zustand';
import * as db from '../data/db';
import type { LetterProgress } from '../data/types';

interface ProgressState {
  loaded: boolean;
  stats: Record<string, LetterProgress>;
  load: () => Promise<void>;
  recordAttempt: (letter: string) => void;
  recordPass: (letter: string) => void;
  reset: () => Promise<void>;
}

/** Per-letter practice progress, persisted in IndexedDB. */
export const useProgress = create<ProgressState>((set, get) => {
  const bump = (letter: string, field: 'attempts' | 'passes') => {
    const prev = get().stats[letter] ?? { letter, attempts: 0, passes: 0, lastSeen: 0 };
    const next = { ...prev, [field]: prev[field] + 1, lastSeen: Date.now() };
    set({ stats: { ...get().stats, [letter]: next } });
    void db.saveProgress(next);
  };
  return {
    loaded: false,
    stats: {},
    async load() {
      const rows = await db.listProgress();
      set({ loaded: true, stats: Object.fromEntries(rows.map((r) => [r.letter, r])) });
    },
    recordAttempt: (letter) => bump(letter, 'attempts'),
    recordPass: (letter) => bump(letter, 'passes'),
    async reset() {
      await db.clearProgress();
      set({ stats: {} });
    },
  };
});
