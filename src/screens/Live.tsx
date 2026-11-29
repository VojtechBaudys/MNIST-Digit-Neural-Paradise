import { useEffect, useState } from 'react';
import { liveHand } from '../features/liveHand';
import { useCamera } from '../features/useCamera';
import { ProbSmoother } from '../practice/logic';
import { useModels, type ActiveModel } from '../state/models';
import { CameraPanel } from '../ui/CameraPanel';
import { ModelPicker } from '../ui/ModelPicker';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';
import styles from './Live.module.css';

const labelOf = (id: string) => id.replace(/^custom:/, '');

/** Smoothed class probabilities for every camera frame, or null with no hand in view. */
function useLiveProbs(model: ActiveModel | null): Float32Array | null {
  const [probs, setProbs] = useState<Float32Array | null>(null);
  useEffect(() => {
    if (!model) return;
    const smoother = new ProbSmoother(0.4);
    const unsubscribe = liveHand.subscribe((s) => {
      if (!s.vector) {
        smoother.reset();
        setProbs(null);
        return;
      }
      setProbs(smoother.push(model.model.predict(s.vector)).slice());
    });
    return () => {
      unsubscribe();
      setProbs(null);
    };
  }, [model]);
  return probs;
}

function Predictions({ probs, classes }: { probs: Float32Array | null; classes: string[] }) {
  const order = classes.map((_, i) => i);
  if (probs) order.sort((a, b) => (probs[b] ?? 0) - (probs[a] ?? 0));
  const best = probs ? order[0] : undefined;
  return (
    <>
      <p className={styles.best} aria-live="polite" data-testid="live-best">
        {best === undefined ? '—' : labelOf(classes[best] ?? '')}
        {best !== undefined && (
          <span className={`num ${styles.bestPct}`}>{((probs?.[best] ?? 0) * 100).toFixed(0)} %</span>
        )}
      </p>
      <ul className={styles.bars} aria-label="All predictions">
        {order.map((i) => {
          const p = probs?.[i] ?? 0;
          return (
            <li key={classes[i]} className={i === best ? styles.top : undefined}>
              <span className={styles.label}>{labelOf(classes[i] ?? '')}</span>
              <span className={styles.track} aria-hidden="true">
                <span className={styles.fill} style={{ width: `${(p * 100).toFixed(1)}%` }} />
              </span>
              <span className="num">{probs ? `${(p * 100).toFixed(0)} %` : '—'}</span>
            </li>
          );
        })}
      </ul>
    </>
  );
}

/** The simplest view of a model: pick it, point the camera, read the percentages. */
export function LiveScreen() {
  const camera = useCamera();
  const { active, loaded, load } = useModels();
  const probs = useLiveProbs(active);

  useEffect(() => {
    if (!loaded) void load();
  }, [loaded, load]);

  const live = camera.status === 'live';
  let status: string;
  if (!active) status = '';
  else if (!live) status = 'Start the camera to see predictions.';
  else if (!probs) status = 'No hand in view.';
  else status = 'Live.';

  return (
    <Screen title="Live">
      <div className={styles.layout}>
        <Section index={1} label="camera">
          <CameraPanel camera={camera} />
        </Section>
        <Section index={2} label="predictions">
          <div className={styles.panel}>
            <ModelPicker always />
            {!loaded ? (
              <p className={styles.note}>Loading.</p>
            ) : !active ? (
              <p className={styles.note}>
                No model yet. Record samples on <a href="#/collect">Collect</a>, then train and save a model
                on <a href="#/train">Train</a>.
              </p>
            ) : (
              <>
                <p className={styles.note} data-testid="live-status">
                  {status}
                </p>
                <Predictions probs={probs} classes={active.classes} />
              </>
            )}
          </div>
        </Section>
      </div>
    </Screen>
  );
}
