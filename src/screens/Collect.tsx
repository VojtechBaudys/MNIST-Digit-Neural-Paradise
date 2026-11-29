import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { liveHand } from '../features/liveHand';
import { useCamera } from '../features/useCamera';
import { Recorder } from '../data/recorder';
import type { HandednessLabel } from '../data/types';
import { useDataset } from '../state/dataset';
import { CameraPanel } from '../ui/CameraPanel';
import { Columns } from '../ui/Columns';
import { Row } from '../ui/Field';
import { downloadText, timestampForFile } from '../ui/files';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';
import styles from './Collect.module.css';

interface Frame {
  features: Float32Array;
  handedness: HandednessLabel;
}

/**
 * Hold-to-record: while active, every live frame is offered to a Recorder that keeps
 * ~10 frames per second and skips near-duplicates. `stop` returns the kept frames.
 */
function useHoldRecorder() {
  const [recording, setRecording] = useState(false);
  const [count, setCount] = useState(0);
  const active = useRef<{ unsubscribe: () => void; frames: Frame[] } | null>(null);

  const start = useCallback(() => {
    if (active.current) return;
    const recorder = new Recorder();
    const frames: Frame[] = [];
    const unsubscribe = liveHand.subscribe((s) => {
      if (!s.vector || !s.frame) return;
      if (recorder.offer(s.vector, performance.now()) === 'keep') {
        frames.push({ features: s.vector.slice(), handedness: s.frame.handedness });
        setCount(frames.length);
      }
    });
    active.current = { unsubscribe, frames };
    setCount(0);
    setRecording(true);
  }, []);

  const stop = useCallback((): Frame[] | null => {
    const a = active.current;
    if (!a) return null;
    a.unsubscribe();
    active.current = null;
    setRecording(false);
    return a.frames;
  }, []);

  useEffect(() => () => active.current?.unsubscribe(), []);

  return { recording, count, start, stop };
}

function ClassList({ selected, onSelect }: { selected: string; onSelect: (id: string) => void }) {
  const { classes, counts, addCustomClass, deleteClass } = useDataset();
  const [name, setName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);

  return (
    <Section index={1} label="classes">
      <div className={styles.classGrid} role="radiogroup" aria-label="Class to record">
        {classes.map((c) => (
          <button
            key={c.id}
            type="button"
            role="radio"
            aria-checked={c.id === selected}
            className={`${styles.classButton} ${c.id === selected ? styles.selected : ''}`}
            onClick={() => onSelect(c.id)}
          >
            <span className={styles.classLabel}>{c.label}</span>
            <span className={`num ${styles.classCount}`}>{counts[c.id] ?? 0}</span>
          </button>
        ))}
      </div>
      <form
        className={styles.addForm}
        onSubmit={(e) => {
          e.preventDefault();
          void addCustomClass(name).then((err) => {
            setError(err);
            if (!err) setName('');
          });
        }}
      >
        <label className={styles.addLabel}>
          <span>Add a custom class</span>
          <input
            className="input"
            value={name}
            onChange={(e) => setName(e.currentTarget.value)}
            maxLength={32}
          />
        </label>
        <button type="submit" className="btn btn-secondary">
          Add
        </button>
      </form>
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}
      {classes
        .filter((c) => !c.builtin)
        .map((c) => (
          <div key={c.id} className={styles.customRow}>
            <span>{c.label}</span>
            {confirmDelete === c.id ? (
              <span className={styles.confirm}>
                <button
                  type="button"
                  className="btn"
                  onClick={() => void deleteClass(c.id).then(() => onSelect('A'))}
                >
                  Delete {counts[c.id] ?? 0} samples
                </button>
                <button type="button" className="btn btn-secondary" onClick={() => setConfirmDelete(null)}>
                  Keep
                </button>
              </span>
            ) : (
              <button type="button" className="btn btn-secondary" onClick={() => setConfirmDelete(c.id)}>
                Delete class
              </button>
            )}
          </div>
        ))}
    </Section>
  );
}

function SessionList({ classId }: { classId: string }) {
  const allSessions = useDataset((s) => s.sessions);
  const sessions = useMemo(() => allSessions.filter((x) => x.classId === classId), [allSessions, classId]);
  const deleteSession = useDataset((s) => s.deleteSession);
  return (
    <Section index={3} label="sessions">
      {sessions.length === 0 ? (
        <p className={styles.note}>No sessions for this class yet.</p>
      ) : (
        <ul className={styles.sessions}>
          {sessions.map((s) => (
            <li key={s.id}>
              <span className="num">{new Date(s.createdAt).toLocaleString()}</span>
              <span className="num">{s.count} samples</span>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void deleteSession(s.id)}
                aria-label={`Delete session from ${new Date(s.createdAt).toLocaleString()}`}
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

function DatasetFiles() {
  const { exportFile, importFile, counts, sessions } = useDataset();
  const [mode, setMode] = useState<'merge' | 'replace'>('merge');
  const [message, setMessage] = useState<{ text: string; error: boolean } | null>(null);
  const total = Object.values(counts).reduce((a, b) => a + b, 0);

  return (
    <Section index={4} label="dataset">
      <Row label="Samples" meta={total} />
      <Row label="Sessions" meta={sessions.length} />
      <div className={styles.buttons}>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={total === 0}
          onClick={() =>
            void exportFile().then((text) => downloadText(`handnet-dataset-${timestampForFile()}.json`, text))
          }
        >
          Export dataset
        </button>
        <label className="btn btn-secondary" data-testid="import-dataset">
          Import dataset
          <input
            type="file"
            accept="application/json,.json"
            className="visually-hidden"
            onChange={(e) => {
              const file = e.currentTarget.files?.[0];
              e.currentTarget.value = '';
              if (!file) return;
              void file
                .text()
                .then((t) => importFile(t, mode))
                .then(() => setMessage({ text: `Imported ${file.name}.`, error: false }))
                .catch((err: unknown) =>
                  setMessage({ text: err instanceof Error ? err.message : String(err), error: true }),
                );
            }}
          />
        </label>
      </div>
      <fieldset className={styles.mode}>
        <legend>When importing</legend>
        <label>
          <input
            type="radio"
            name="import-mode"
            checked={mode === 'merge'}
            onChange={() => setMode('merge')}
          />{' '}
          Add to my samples
        </label>
        <label>
          <input
            type="radio"
            name="import-mode"
            checked={mode === 'replace'}
            onChange={() => setMode('replace')}
          />{' '}
          Replace my samples
        </label>
      </fieldset>
      {message && (
        <p className={message.error ? styles.error : styles.note} role={message.error ? 'alert' : 'status'}>
          {message.text}
        </p>
      )}
      <p className={styles.note}>Samples are stored in this browser only. Export them to keep a copy.</p>
    </Section>
  );
}

export function CollectScreen() {
  const camera = useCamera();
  const { loaded, load, classes, saveSession, counts } = useDataset();
  const [selected, setSelected] = useState('A');
  const [lastSaved, setLastSaved] = useState<string | null>(null);

  useEffect(() => {
    if (!loaded) void load();
  }, [loaded, load]);

  const hold = useHoldRecorder();
  const finish = () => {
    const frames = hold.stop();
    if (frames === null) return;
    if (frames.length === 0) {
      setLastSaved('Nothing recorded. Keep your hand in view while you hold the button.');
      return;
    }
    void saveSession(selected, frames).then(() => setLastSaved(`Saved ${frames.length} samples.`));
  };

  const label = classes.find((c) => c.id === selected)?.label ?? selected;
  const live = camera.status === 'live';

  return (
    <Screen title="Collect">
      <Columns
        left={<ClassList selected={selected} onSelect={setSelected} />}
        main={
          <Section index={2} label="record">
            <CameraPanel camera={camera} />
            <div className={styles.record}>
              <p className={styles.target}>
                Class <strong>{label}</strong> · <span className="num">{counts[selected] ?? 0}</span> samples
              </p>
              <button
                type="button"
                className={`btn ${styles.holdButton}`}
                disabled={!live}
                aria-pressed={hold.recording}
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  hold.start();
                }}
                onPointerUp={finish}
                onPointerCancel={finish}
                onKeyDown={(e) => {
                  if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
                    e.preventDefault();
                    hold.start();
                  }
                }}
                onKeyUp={(e) => {
                  if (e.key === ' ' || e.key === 'Enter') finish();
                }}
                onBlur={finish}
              >
                {hold.recording ? `Recording · ${hold.count}` : 'Hold to record'}
              </button>
              <p className={styles.note} aria-live="polite">
                {live
                  ? hold.recording
                    ? 'Move your hand a little to vary the samples.'
                    : (lastSaved ?? 'Form the handshape, then hold the button (or the space bar).')
                  : 'Start the camera to record.'}
              </p>
            </div>
          </Section>
        }
        right={
          <>
            <SessionList classId={selected} />
            <DatasetFiles />
          </>
        }
      />
    </Screen>
  );
}
