import { useEffect, useMemo, useState } from 'react';
import { getSample } from '../../data/db';
import type { Sample } from '../../data/types';
import { hashParam } from '../../routes';
import { useExplainInput, type ExplainInput } from '../../state/explainInput';

export type SourceState =
  | { status: 'none' }
  | { status: 'loading' }
  | { status: 'missing'; sampleId: string }
  | { status: 'error'; message: string }
  | { status: 'ready'; key: string; input: ExplainInput; sampleId: string | null };

/** The `sample` parameter of the current hash, kept in sync with hash changes. */
export function useHashSampleId(): string | null {
  const [id, setId] = useState(() => hashParam(window.location.hash, 'sample'));
  useEffect(() => {
    const onHash = () => setId(hashParam(window.location.hash, 'sample'));
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  return id;
}

type Loaded =
  | { id: string; sample: Sample | undefined; error?: undefined }
  | { id: string; sample?: undefined; error: string };

const inputIds = new WeakMap<ExplainInput, number>();
let nextInputId = 1;
function storeKey(input: ExplainInput): string {
  let id = inputIds.get(input);
  if (id === undefined) {
    id = nextInputId++;
    inputIds.set(input, id);
  }
  return `store:${id}`;
}

/**
 * What to explain: a `#/explain?sample=<id>` hash first (loaded from IndexedDB), else the
 * vector another screen put in `useExplainInput`, else nothing (the screen shows a picker).
 */
export function useExplainSource(): SourceState {
  const sampleId = useHashSampleId();
  const stored = useExplainInput((s) => s.input);
  const [loaded, setLoaded] = useState<Loaded | null>(null);

  useEffect(() => {
    if (!sampleId) return;
    let alive = true;
    getSample(sampleId)
      .then((sample) => alive && setLoaded({ id: sampleId, sample }))
      .catch(
        (e: unknown) =>
          alive && setLoaded({ id: sampleId, error: e instanceof Error ? e.message : String(e) }),
      );
    return () => {
      alive = false;
    };
  }, [sampleId]);

  return useMemo((): SourceState => {
    if (sampleId) {
      if (loaded?.id !== sampleId) return { status: 'loading' };
      if (loaded.error !== undefined) return { status: 'error', message: loaded.error };
      const sample = loaded.sample;
      if (!sample) return { status: 'missing', sampleId };
      return {
        status: 'ready',
        key: `sample:${sample.id}`,
        sampleId: sample.id,
        input: {
          features: sample.features,
          classId: sample.classId,
          source: 'sample',
          label: `Sample ${sample.id.slice(0, 8)}`,
        },
      };
    }
    if (stored) return { status: 'ready', key: storeKey(stored), sampleId: null, input: stored };
    return { status: 'none' };
  }, [sampleId, loaded, stored]);
}
