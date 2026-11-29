import type { ClassDef } from '../../data/classes';
import { toTrainingArrays, type TrainingArrays } from '../../data/trainingSet';
import type { Sample } from '../../data/types';

/**
 * The classes a fresh model is trained on: every class that has samples, in the
 * class list order. A loaded model keeps its own class list instead.
 */
export function classesWithSamples(classes: readonly ClassDef[], samples: readonly Sample[]): string[] {
  const present = new Set(samples.map((s) => s.classId));
  return classes.filter((c) => present.has(c.id)).map((c) => c.id);
}

export function buildArrays(
  samples: readonly Sample[],
  classIds: readonly string[],
): TrainingArrays & { sampleIds: string[] } {
  const known = new Set(classIds);
  const kept = samples.filter((s) => known.has(s.classId));
  return { ...toTrainingArrays(kept, classIds), sampleIds: kept.map((s) => s.id) };
}
