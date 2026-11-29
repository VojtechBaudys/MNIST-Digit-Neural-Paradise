import { useEffect, useState } from 'react';
import { LOW_LIGHT_LUMA, videoLuma } from '../features/brightness';
import type { CameraStatus } from '../features/camera';
import { liveHand } from '../features/liveHand';
import type { UseCamera } from '../features/useCamera';
import { useStoreSnapshot } from '../features/useStoreSnapshot';
import { HandOverlay, useLiveHandSummary } from '../viz/HandOverlayView';
import styles from './CameraPanel.module.css';

interface CameraPanelProps {
  /** From useCamera(); the owner decides what else reads the live hand. */
  camera: UseCamera;
}

const PROBLEMS: Partial<Record<CameraStatus, string>> = {
  denied: 'Camera access is blocked. Allow it in your browser’s site settings, then try again.',
  'no-camera': 'No camera found. Connect one, then try again.',
  error: 'The camera could not start. Close other apps that use it, then try again.',
};

/** Mirrored camera view with the landmark overlay and the permission states. */
export function CameraPanel({ camera }: CameraPanelProps) {
  const { status, detector, videoRef, start, stop } = camera;
  const live = status === 'live';
  const problem = PROBLEMS[status];

  return (
    <div className={styles.panel}>
      <div className={styles.frame} data-status={status}>
        {/* Always mounted so start() can attach the stream. The frame is mirrored for display only. */}
        <video
          ref={videoRef}
          className={`${styles.video} ${styles.mirror}`}
          muted
          playsInline
          aria-label="Camera view, mirrored"
        />
        {live && <HandOverlay videoRef={videoRef} className={`${styles.overlay} ${styles.mirror}`} />}
        {!live && (
          <div className={styles.placeholder}>
            {status === 'requesting' ? (
              <p>Waiting for camera permission.</p>
            ) : (
              <>
                {problem ? (
                  <p className={styles.problem} role="alert">
                    {problem}
                  </p>
                ) : (
                  <p>Your camera stays on this device.</p>
                )}
                <button type="button" className="btn" onClick={() => void start()}>
                  {problem ? 'Try again' : 'Start camera'}
                </button>
              </>
            )}
          </div>
        )}
      </div>

      {live && (
        <div className={styles.bar}>
          <LiveStatus detector={detector} videoRef={videoRef} />
          <button type="button" className="btn btn-secondary" onClick={stop}>
            Stop camera
          </button>
        </div>
      )}
    </div>
  );
}

function useLowLight(videoRef: UseCamera['videoRef']): boolean {
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const id = setInterval(() => {
      const video = videoRef.current;
      const luma = video ? videoLuma(video) : null;
      setDark(luma !== null && luma < LOW_LIGHT_LUMA);
    }, 1000);
    return () => clearInterval(id);
  }, [videoRef]);
  return dark;
}

function LiveStatus({
  detector,
  videoRef,
}: {
  detector: UseCamera['detector'];
  videoRef: UseCamera['videoRef'];
}) {
  const dark = useLowLight(videoRef);
  const summary = useLiveHandSummary();
  const handInView = useStoreSnapshot(liveHand, (s) => s.frame !== null);
  const running = useStoreSnapshot(liveHand, (s) => s.frames > 0);

  if (detector === 'loading' || (detector === 'ready' && !running)) {
    return (
      <p className={styles.status} aria-live="polite">
        Loading the hand model.
      </p>
    );
  }
  if (detector === 'error') {
    return (
      <p className={`${styles.status} ${styles.problem}`} role="alert">
        The hand model could not load. Reload the page to try again.
      </p>
    );
  }
  return (
    <p className={styles.status} aria-live="polite" data-testid="hand-status">
      {handInView ? summary : <span className={styles.problem}>No hand in view.</span>}
      {dark && (
        <span className={`${styles.problem} ${styles.hint}`} data-testid="low-light">
          {' '}
          The picture is dark. Add light in front of you.
        </span>
      )}
    </p>
  );
}
