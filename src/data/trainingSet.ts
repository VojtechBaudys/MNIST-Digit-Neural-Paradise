import { FEATURE_LENGTH, type Sample } from './types';

export interface TrainingArrays {
  /** Row-major samples × 63. */
  X: Float32Array;
  /** Class index into `classIds`. */
  y: Uint16Array;
  /** Session id of each row, for the session-based validation split. */
  sessionIds: string[];
  classIds: string[];
}

/** Packs samples into training arrays. Samples whose class is not in `classIds` are dropped. */
export function toTrainingArrays(samples: readonly Sample[], classIds: readonly string[]): TrainingArrays {
  const index = new Map(classIds.map((id, i) => [id, i]));
  const kept = samples.filter((s) => index.has(s.classId) && s.features.length === FEATURE_LENGTH);
  const X = new Float32Array(kept.length * FEATURE_LENGTH);
  const y = new Uint16Array(kept.length);
  kept.forEach((s, i) => {
    X.set(s.features, i * FEATURE_LENGTH);
    y[i] = index.get(s.classId)!;
  });
  return { X, y, sessionIds: kept.map((s) => s.sessionId), classIds: [...classIds] };
}

export interface SessionSplit {
  train: number[];
  val: number[];
  valSessions: string[];
}

/**
 * Splits row indices into train and validation by recording session. Consecutive
 * frames are near-duplicates, so a random frame split would leak and inflate
 * validation accuracy. For each class with at least two sessions, about
 * `valFraction` of its sessions (at least one) go to validation; a class with a
 * single session stays in training only.
 */
export function splitBySession(
  y: Uint16Array,
  sessionIds: readonly string[],
  valFraction: number,
  rand: () => number,
): SessionSplit {
  const sessionsByClass = new Map<number, string[]>();
  sessionIds.forEach((sid, i) => {
    const cls = y[i]!;
    const list = sessionsByClass.get(cls) ?? [];
    if (!list.includes(sid)) list.push(sid);
    sessionsByClass.set(cls, list);
  });
  const valSessions = new Set<string>();
  for (const cls of [...sessionsByClass.keys()].sort((a, b) => a - b)) {
    const list = [...sessionsByClass.get(cls)!].sort();
    if (list.length < 2 || valFraction <= 0) continue;
    // Seeded Fisher–Yates, then take the first k.
    for (let i = list.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [list[i], list[j]] = [list[j]!, list[i]!];
    }
    const k = Math.min(list.length - 1, Math.max(1, Math.round(list.length * valFraction)));
    list.slice(0, k).forEach((s) => valSessions.add(s));
  }
  const train: number[] = [];
  const val: number[] = [];
  sessionIds.forEach((sid, i) => (valSessions.has(sid) ? val : train).push(i));
  return { train, val, valSessions: [...valSessions].sort() };
}

/** Counts samples per class index. */
export function classCounts(y: Uint16Array, numClasses: number): number[] {
  const counts = new Array<number>(numClasses).fill(0);
  for (const c of y) counts[c] = (counts[c] ?? 0) + 1;
  return counts;
}
