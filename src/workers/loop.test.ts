import { describe, expect, it } from 'vitest';
import { defaultArch } from '../engine';
import { TrainController } from './controller';
import { TrainLoop } from './loop';
import { DEFAULT_TRAIN_UI_CONFIG, type WorkerToUi } from './protocol';

function make() {
  const msgs: WorkerToUi[] = [];
  const ctl = new TrainController((m) => msgs.push(m));
  ctl.init(defaultArch(2), 1, ['A', 'B']);
  ctl.configure({ ...DEFAULT_TRAIN_UI_CONFIG, epochs: 3, batch: 4 });
  const n = 40;
  const X = new Float32Array(n * 63).map((_, i) => ((i * 7919) % 13) / 13);
  const y = Uint16Array.from({ length: n }, (_, i) => i % 2);
  const sessions = Array.from({ length: n }, (_, i) => `s${i % 4}`);
  ctl.setData(X, y, sessions);
  const queue: (() => void)[] = [];
  let t = 0;
  const loop = new TrainLoop(
    ctl,
    (m) => msgs.push(m),
    (fn) => queue.push(fn),
    () => (t += 1), // every call advances 1 ms
  );
  const drain = (max = 1000) => {
    for (let i = 0; i < max && queue.length; i++) queue.shift()!();
  };
  return { ctl, loop, msgs, drain, queue };
}

describe('TrainLoop', () => {
  it('runs to completion in slices and throttles snapshots', () => {
    const { loop, msgs, drain, ctl } = make();
    loop.start();
    drain();
    expect(ctl.currentStatus).toBe('done');
    expect(loop.isRunning).toBe(false);
    const snaps = msgs.filter((m) => m.type === 'snapshot').length;
    const epochs = msgs.filter((m) => m.type === 'epochEnd').length;
    expect(epochs).toBe(3);
    expect(snaps).toBeGreaterThan(0);
    // 30 steps over ~30+ ms of fake time: far fewer snapshots than steps.
    expect(snaps).toBeLessThan(10);
  });

  it('pause stops scheduling, step trains exactly one batch', () => {
    const { loop, msgs, queue, ctl } = make();
    loop.start();
    loop.pause();
    queue.shift()?.();
    expect(ctl.currentStatus).toBe('paused');
    const before = msgs.filter((m) => m.type === 'progress').length;
    loop.stepOnce();
    const progress = msgs.filter((m) => m.type === 'progress');
    expect(progress.length).toBe(before + 1);
    const last = progress.at(-1);
    expect(last?.type === 'progress' && last.step).toBe(1);
  });
});
