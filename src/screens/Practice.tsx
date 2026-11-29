import { useEffect, useMemo, useRef, useState } from 'react';
import { ISL_STATIC_LETTERS } from '../data/classes';
import { liveHand } from '../features/liveHand';
import { useCamera } from '../features/useCamera';
import {
  DEFAULT_PASS_CONFIG,
  PassDetector,
  pickNextLetter,
  ProbSmoother,
  smoothedPassRate,
  topK,
  type PassPhase,
} from '../practice/logic';
import { useExplainInput } from '../state/explainInput';
import { useModels, type ActiveModel } from '../state/models';
import { useProgress } from '../state/progress';
import { CameraPanel } from '../ui/CameraPanel';
import { Columns } from '../ui/Columns';
import { LiveReadout } from '../ui/LiveReadout';
import { Screen } from '../ui/Screen';
import { SelectField } from '../ui/Field';
import { Section } from '../ui/Section';
import { NormalizedHand } from '../viz/HandOverlayView';
import styles from './Practice.module.css';

interface LiveView {
  phase: PassPhase;
  progress: number;
  /** Smoothed probabilities, or null with no hand in view. */
  probs: Float32Array | null;
  /** At least one camera frame has been processed. */
  started: boolean;
}

const IDLE: LiveView = { phase: 'no-hand', progress: 0, probs: null, started: false };

/** Letters the model can check: ISL letters among its classes, in alphabet order. */
function practiceLetters(model: ActiveModel | null): string[] {
  if (!model) return [];
  const known = new Set(model.classes);
  return ISL_STATIC_LETTERS.filter((l) => known.has(l));
}

/**
 * Runs live inference on the main thread for every camera frame: predict → EMA → pass detector.
 * Returns the view state and the frozen vector of the latest frame.
 */
function usePracticeLoop(
  model: ActiveModel | null,
  target: string | null,
  onAttempt: () => void,
  onPass: () => void,
) {
  const [view, setView] = useState<LiveView>(IDLE);
  const handlers = useRef({ onAttempt, onPass });
  useEffect(() => {
    handlers.current = { onAttempt, onPass };
  });

  useEffect(() => {
    if (!model || !target) return;
    const targetIdx = model.classes.indexOf(target);
    const smoother = new ProbSmoother(0.4);
    const detector = new PassDetector(DEFAULT_PASS_CONFIG);
    const unsubscribe = liveHand.subscribe((s) => {
      const now = performance.now();
      if (!s.vector) {
        smoother.reset();
        const u = detector.update(now, null);
        setView({ phase: u.phase, progress: u.progress, probs: null, started: true });
        return;
      }
      const probs = smoother.push(model.model.predict(s.vector)).slice();
      const u = detector.update(now, probs[targetIdx] ?? 0);
      if (u.attemptStarted) handlers.current.onAttempt();
      if (u.justPassed) handlers.current.onPass();
      setView({ phase: u.phase, progress: u.progress, probs, started: true });
    });
    return () => {
      unsubscribe();
      setView(IDLE);
    };
  }, [model, target]);

  return view;
}

function PredictionBars({
  probs,
  classes,
  target,
}: {
  probs: Float32Array;
  classes: string[];
  target: string;
}) {
  const targetIdx = classes.indexOf(target);
  const top = topK(probs, 5);
  if (targetIdx >= 0 && !top.includes(targetIdx)) top.push(targetIdx);
  return (
    <ul className={styles.bars} aria-label="Top predictions">
      {top.map((i) => {
        const p = probs[i] ?? 0;
        const label = classes[i] ?? '';
        return (
          <li key={i} className={i === targetIdx ? styles.targetBar : undefined}>
            <span className={styles.barLabel}>{label}</span>
            <span className={styles.track} aria-hidden="true">
              <span className={styles.fill} style={{ width: `${(p * 100).toFixed(1)}%` }} />
            </span>
            <span className="num">{(p * 100).toFixed(0)} %</span>
          </li>
        );
      })}
    </ul>
  );
}

function Results({ letters }: { letters: string[] }) {
  const stats = useProgress((s) => s.stats);
  const reset = useProgress((s) => s.reset);
  const [confirm, setConfirm] = useState(false);
  const practised = letters.filter((l) => (stats[l]?.attempts ?? 0) > 0);
  const passed = letters.filter((l) => (stats[l]?.passes ?? 0) > 0);
  return (
    <Section index={4} label="results">
      <p className={styles.summary}>
        <span className="num">{passed.length}</span> of <span className="num">{letters.length}</span> letters
        passed at least once · <span className="num">{practised.length}</span> practised
      </p>
      <table className={styles.results}>
        <thead>
          <tr>
            <th scope="col">Letter</th>
            <th scope="col">Passes</th>
            <th scope="col">Attempts</th>
            <th scope="col">Rate</th>
          </tr>
        </thead>
        <tbody>
          {letters.map((l) => {
            const s = stats[l];
            return (
              <tr key={l}>
                <th scope="row">{l}</th>
                <td className="num">{s?.passes ?? 0}</td>
                <td className="num">{s?.attempts ?? 0}</td>
                <td className="num">
                  {s?.attempts ? `${Math.round((s.passes / s.attempts) * 100)} %` : '—'}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {confirm ? (
        <div className={styles.buttons}>
          <button type="button" className="btn" onClick={() => void reset().then(() => setConfirm(false))}>
            Clear progress
          </button>
          <button type="button" className="btn btn-secondary" onClick={() => setConfirm(false)}>
            Keep
          </button>
        </div>
      ) : (
        <button type="button" className="btn btn-secondary" onClick={() => setConfirm(true)}>
          Reset progress
        </button>
      )}
    </Section>
  );
}

const pct = (v: number | null) => (v === null ? '' : ` · ${(v * 100).toFixed(1)} %`);

/** Chooses the active model (shared with Train and Explain). Hidden when there is nothing to choose. */
function ModelPicker() {
  const saved = useModels((s) => s.models);
  const base = useModels((s) => s.base);
  const active = useModels((s) => s.active);
  const activate = useModels((s) => s.activate);
  const options = useMemo(() => {
    const all = base ? [base, ...saved] : saved;
    const list = all.map((m) => ({ value: m.id, label: `${m.name}${pct(m.metrics.valAcc)}` }));
    return active ? list : [{ value: '', label: 'Choose a model' }, ...list];
  }, [base, saved, active]);
  if (options.length === 0 || (options.length === 1 && active)) return null;
  return (
    <SelectField
      label="Model"
      value={active?.id ?? ''}
      options={options}
      onChange={(id) => {
        if (id) void activate(id);
      }}
    />
  );
}

const PHASE_TEXT: Record<PassPhase, string> = {
  'no-hand': 'No hand in view.',
  searching: 'Form the letter.',
  holding: 'Hold it.',
  passed: 'Passed.',
  next: 'Passed.',
};

export function PracticeScreen() {
  const camera = useCamera();
  const { active, loaded: modelsLoaded, load: loadModels } = useModels();
  const { loaded: progressLoaded, load: loadProgress, recordAttempt, recordPass } = useProgress();
  const stats = useProgress((s) => s.stats);
  const letters = useMemo(() => practiceLetters(active), [active]);
  const hasModels = useModels((s) => s.models.length > 0 || s.base !== null);
  const [target, setTarget] = useState<string | null>(null);
  const [round, setRound] = useState(0);

  useEffect(() => {
    if (!modelsLoaded) void loadModels();
    if (!progressLoaded) void loadProgress();
  }, [modelsLoaded, loadModels, progressLoaded, loadProgress]);

  const current = target && letters.includes(target) ? target : null;
  const next = () => {
    setTarget(pickNextLetter(letters, useProgress.getState().stats, current, Math.random));
    setRound((r) => r + 1);
  };

  const view = usePracticeLoop(
    active,
    current ? `${current}` : null,
    () => current && recordAttempt(current),
    () => current && recordPass(current),
  );

  // After the cooldown, move on to the next letter.
  const phase = view.phase;
  useEffect(() => {
    if (phase !== 'next') return;
    const id = setTimeout(() => {
      setTarget(pickNextLetter(letters, useProgress.getState().stats, current, Math.random));
      setRound((r) => r + 1);
    }, 0);
    return () => clearTimeout(id);
  }, [phase, letters, current]);

  const live = camera.status === 'live';
  const rate = current ? smoothedPassRate(stats[current]) : null;

  let letterPanel;
  if (!modelsLoaded) {
    letterPanel = <p className={styles.note}>Loading.</p>;
  } else if (active && letters.length === 0) {
    letterPanel = (
      <p className={styles.note}>
        This model knows no ISL letters. Choose another model or train one on <a href="#/train">Train</a>.
      </p>
    );
  } else if (!active) {
    letterPanel = (
      <div className={styles.empty}>
        <p>
          {hasModels ? 'Choose a model to practise with.' : 'There is no model that knows ISL letters yet.'}
        </p>
        <p className={styles.note}>
          Record samples for a few letters on <a href="#/collect">Collect</a>, then train and save a model on{' '}
          <a href="#/train">Train</a>.
        </p>
      </div>
    );
  } else if (!current) {
    letterPanel = (
      <div className={styles.empty}>
        <p>
          Your model knows <span className="num">{letters.length}</span> letters: {letters.join(' ')}.
        </p>
        <button type="button" className="btn" onClick={next}>
          Start practice
        </button>
      </div>
    );
  } else {
    letterPanel = (
      <div className={styles.letterPanel} key={round}>
        <p className={styles.letter} aria-live="polite" aria-label={`Target letter ${current}`}>
          {current}
        </p>
        <div
          className={styles.reference}
          role="img"
          aria-label={`Reference handshape for ${current}: not available yet`}
        >
          <span>Reference image</span>
          <span className={styles.note}>Not available yet.</span>
        </div>
        <p
          className={phase === 'no-hand' && live && view.started ? styles.warning : styles.status}
          data-testid="practice-status"
        >
          {!live
            ? 'Start the camera to practise.'
            : view.started
              ? PHASE_TEXT[phase]
              : 'Waiting for the camera.'}
        </p>
        <div
          className={styles.holdTrack}
          role="progressbar"
          aria-label="Hold progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(view.progress * 100)}
        >
          <span className={styles.holdFill} style={{ width: `${view.progress * 100}%` }} />
        </div>
        <p className={styles.note}>Hold the letter for 0.6 seconds.</p>
        <div className={styles.buttons}>
          <button type="button" className="btn btn-secondary" onClick={next}>
            Skip
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={!view.probs}
            onClick={() => {
              const vector = liveHand.get().vector;
              if (!vector) return;
              useExplainInput.getState().setExplainInput({
                features: vector.slice(),
                classId: current,
                source: 'practice',
                label: `Frame from Practice, target ${current}`,
              });
              window.location.hash = '#/explain';
            }}
          >
            Explain this frame
          </button>
        </div>
        {rate !== null && (
          <p className={`num ${styles.meta}`}>
            {stats[current]?.passes ?? 0} / {stats[current]?.attempts ?? 0} passed before
          </p>
        )}
      </div>
    );
  }

  return (
    <Screen title="Practice">
      <Columns
        left={
          <Section index={1} label="letter">
            <ModelPicker />
            {letterPanel}
          </Section>
        }
        main={
          <Section index={2} label="camera">
            <CameraPanel camera={camera} />
            {current && active && view.probs && (
              <PredictionBars probs={view.probs} classes={active.classes} target={current} />
            )}
          </Section>
        }
        right={
          <>
            <Section index={3} label="details">
              <div className={styles.details}>
                <figure className={styles.figure}>
                  <NormalizedHand className={styles.normalized} />
                  <figcaption className={styles.caption}>
                    What the network sees: wrist at the origin, scaled to the palm, left hands turned into
                    right hands. Drawn mirrored like the video. Larger dots are nearer the camera.
                  </figcaption>
                </figure>
                {active && <p className={styles.note}>Model: {active.name}</p>}
                <LiveReadout />
              </div>
            </Section>
            {letters.length > 0 && <Results letters={letters} />}
          </>
        }
      />
    </Screen>
  );
}
