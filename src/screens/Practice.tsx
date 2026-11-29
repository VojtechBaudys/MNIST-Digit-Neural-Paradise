import { useCamera } from '../features/useCamera';
import { CameraPanel } from '../ui/CameraPanel';
import { Columns } from '../ui/Columns';
import { LiveReadout } from '../ui/LiveReadout';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';
import { NormalizedHand } from '../viz/HandOverlayView';
import styles from './Practice.module.css';

export function PracticeScreen() {
  const camera = useCamera();

  return (
    <Screen title="Practice">
      <Columns
        left={<Section index={1} label="setup" />}
        main={
          <Section index={2} label="practice">
            <CameraPanel camera={camera} />
          </Section>
        }
        right={
          <Section index={3} label="details">
            <div className={styles.details}>
              <figure className={styles.figure}>
                <NormalizedHand className={styles.normalized} />
                <figcaption className={styles.caption}>
                  What the network sees: wrist at the origin, scaled to the palm, left hands turned into right
                  hands. Drawn mirrored like the video. Larger dots are nearer the camera.
                </figcaption>
              </figure>
              <LiveReadout />
            </div>
          </Section>
        }
      />
    </Screen>
  );
}
