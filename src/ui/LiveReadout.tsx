import { liveHand } from '../features/liveHand';
import { useStoreSnapshot } from '../features/useStoreSnapshot';
import styles from './LiveReadout.module.css';

const DASH = '—';

/** Mono readout of the detection loop: frame rate, detect time, delegate, hand. Updates at 4 Hz. */
export function LiveReadout() {
  const s = useStoreSnapshot(liveHand, (st) => {
    const running = st.frames > 0;
    return {
      fps: running ? `${st.fps.toFixed(0)} fps` : DASH,
      detect: running && st.detectMs > 0 ? `${st.detectMs.toFixed(1)} ms` : DASH,
      delegate: st.delegate ?? DASH,
      hand: st.frame
        ? `${st.frame.handedness.toLowerCase()} · ${st.frame.score.toFixed(2)}`
        : running
          ? 'none'
          : DASH,
    };
  });

  return (
    <dl className={styles.list}>
      <div className={styles.row}>
        <dt>Frame rate</dt>
        <dd className="num" data-testid="readout-fps">
          {s.fps}
        </dd>
      </div>
      <div className={styles.row}>
        <dt>Detection</dt>
        <dd className="num" data-testid="readout-detect">
          {s.detect}
        </dd>
      </div>
      <div className={styles.row}>
        <dt>Delegate</dt>
        <dd className="num" data-testid="readout-delegate">
          {s.delegate}
        </dd>
      </div>
      <div className={styles.row}>
        <dt>Hand</dt>
        <dd className="num">{s.hand}</dd>
      </div>
    </dl>
  );
}
