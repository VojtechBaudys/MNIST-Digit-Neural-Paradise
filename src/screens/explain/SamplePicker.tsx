import { useEffect, useMemo, useState } from 'react';
import { listSamples } from '../../data/db';
import type { Sample } from '../../data/types';
import { SelectField } from '../../ui/Field';
import styles from './Explain.module.css';

interface SamplePickerProps {
  /** Display label for a class id. */
  label: (classId: string) => string;
  /** The sample shown now, to preselect its class. */
  currentId: string | null;
}

/** Choose any stored sample: a class, then one of its samples. Opens it via the hash. */
export function SamplePicker({ label, currentId }: SamplePickerProps) {
  const [samples, setSamples] = useState<Sample[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [classId, setClassId] = useState<string | null>(null);
  const [sampleId, setSampleId] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    listSamples()
      .then((s) => alive && setSamples(s.sort((a, b) => a.createdAt - b.createdAt)))
      .catch((e: unknown) => alive && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      alive = false;
    };
  }, []);

  const byClass = useMemo(() => {
    const map = new Map<string, Sample[]>();
    for (const s of samples ?? []) {
      const list = map.get(s.classId);
      if (list) list.push(s);
      else map.set(s.classId, [s]);
    }
    return map;
  }, [samples]);

  if (error) return <p className={styles.error}>{error}</p>;
  if (!samples) return <p className={styles.note}>Loading samples.</p>;
  if (samples.length === 0) {
    return (
      <p className={styles.note}>
        No samples yet. Record some on the <a href="#/collect">Collect</a> screen.
      </p>
    );
  }

  const current = currentId ? samples.find((s) => s.id === currentId) : undefined;
  const classIds = [...byClass.keys()];
  const cls = classId ?? current?.classId ?? classIds[0] ?? '';
  const inClass = byClass.get(cls) ?? [];
  const chosen = inClass.find((s) => s.id === sampleId) ?? (current?.classId === cls ? current : inClass[0]);

  return (
    <div className={styles.stack}>
      <SelectField
        label="Class"
        value={cls}
        options={classIds.map((id) => ({
          value: id,
          label: `${label(id)} (${byClass.get(id)?.length ?? 0})`,
        }))}
        onChange={(v) => {
          setClassId(v);
          setSampleId(null);
        }}
      />
      <SelectField
        label="Sample"
        value={chosen?.id ?? ''}
        options={inClass.map((s, i) => ({ value: s.id, label: `${i + 1} · ${s.id.slice(0, 8)}` }))}
        onChange={setSampleId}
      />
      <button
        type="button"
        className="btn btn-secondary"
        disabled={!chosen || chosen.id === currentId}
        onClick={() => {
          if (chosen) window.location.hash = `#/explain?sample=${encodeURIComponent(chosen.id)}`;
        }}
      >
        Explain this sample
      </button>
    </div>
  );
}
