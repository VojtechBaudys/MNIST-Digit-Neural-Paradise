import type { TrainController } from './controller';
import type { WorkerToUi } from './protocol';

/** Snapshots and progress are sent at most this often (≤20 Hz, PLAN.md 2.3). */
export const SNAPSHOT_INTERVAL_MS = 50;
/** Train in slices of this length, then yield so pause/step messages get through. */
export const SLICE_MS = 12;

/**
 * Drives a TrainController in time slices. `schedule` and `now` are injected so the
 * loop can be tested without a worker.
 */
export class TrainLoop {
  private running = false;
  private lastSent = -Infinity;
  private scheduled = false;

  constructor(
    private readonly ctl: TrainController,
    private readonly emit: (msg: WorkerToUi) => void,
    private readonly schedule: (fn: () => void) => void,
    private readonly now: () => number,
  ) {}

  start(): void {
    this.running = true;
    this.ctl.setRunning(true);
    this.kick();
  }

  pause(): void {
    this.running = false;
    this.ctl.setRunning(false);
    this.flush();
  }

  /** One batch, then report immediately. */
  stepOnce(): void {
    this.running = false;
    this.ctl.step();
    if (this.ctl.currentStatus !== 'done') this.ctl.setRunning(false);
    this.flush();
  }

  /** Sends progress and a snapshot now, ignoring the throttle. */
  flush(): void {
    this.lastSent = this.now();
    const p = this.ctl.progress();
    if (p) this.emit(p);
    const s = this.ctl.snapshot();
    if (s) this.emit(s);
  }

  get isRunning(): boolean {
    return this.running;
  }

  private kick(): void {
    if (this.scheduled) return;
    this.scheduled = true;
    this.schedule(() => {
      this.scheduled = false;
      this.tick();
    });
  }

  private tick(): void {
    if (!this.running) return;
    const end = this.now() + SLICE_MS;
    let more = true;
    while (more && this.now() < end) more = this.ctl.step();
    if (this.now() - this.lastSent >= SNAPSHOT_INTERVAL_MS || !more) this.flush();
    if (!more) {
      this.running = false;
      return;
    }
    this.kick();
  }
}
