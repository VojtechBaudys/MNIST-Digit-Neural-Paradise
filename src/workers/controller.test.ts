import { describe, expect, it } from 'vitest';
import { defaultArch, Rng } from '../engine';
import { TrainController } from './controller';
import { DEFAULT_TRAIN_UI_CONFIG, type WorkerToUi } from './protocol';

/** 4 well-separated classes, 4 sessions each, 20 frames per session with session-level jitter. */
function synthetic(seed = 3) {
  const rng = new Rng(seed);
  const rows: number[][] = [];
  const y: number[] = [];
  const sessionIds: string[] = [];
  const centers = Array.from({ length: 4 }, () => Array.from({ length: 63 }, () => rng.gaussian()));
  for (let c = 0; c < 4; c++) {
    for (let s = 0; s < 4; s++) {
      const offset = Array.from({ length: 63 }, () => rng.gaussian() * 0.2);
      for (let f = 0; f < 20; f++) {
        rows.push(centers[c]!.map((v, i) => v + offset[i]! + rng.gaussian() * 0.1));
        y.push(c);
        sessionIds.push(`c${c}s${s}`);
      }
    }
  }
  return { X: Float32Array.from(rows.flat()), y: Uint16Array.from(y), sessionIds };
}

function setup() {
  const msgs: WorkerToUi[] = [];
  const ctl = new TrainController((m) => msgs.push(m));
  const data = synthetic();
  ctl.init(defaultArch(4), 1, ['A', 'B', 'C', 'D']);
  ctl.configure({ ...DEFAULT_TRAIN_UI_CONFIG, epochs: 20, lr: 0.01 });
  ctl.setData(data.X, data.y, data.sessionIds);
  return { ctl, msgs, data };
}

describe('TrainController', () => {
  it('splits by session and reports state', () => {
    const { ctl } = setup();
    const st = ctl.state();
    expect(st.status).toBe('ready');
    expect(st.valSessions).toBe(4); // one per class
    expect(st.valRows).toBe(80);
    expect(st.trainRows).toBe(240);
  });

  it('trains to high validation accuracy and emits epoch ends', () => {
    const { ctl, msgs, data } = setup();
    ctl.setRunning(true);
    while (ctl.step()) {
      /* train to completion */
    }
    const epochs = msgs.filter((m) => m.type === 'epochEnd');
    expect(epochs).toHaveLength(20);
    const last = epochs.at(-1)!;
    expect(last.type === 'epochEnd' && last.on).toBe('val');
    expect(last.type === 'epochEnd' && last.valAcc).toBeGreaterThan(0.9);
    if (last.type === 'epochEnd') {
      const total = last.confusion.reduce((a, b) => a + b, 0);
      expect(total).toBe(80);
      expect(last.evalRows.length).toBe(80);
      expect(Array.from(last.evalTrue)).toEqual(Array.from(last.evalRows, (r) => data.y[r]));
    }
    expect(msgs.some((m) => m.type === 'done')).toBe(true);
    expect(ctl.currentStatus).toBe('done');
    expect(ctl.step()).toBe(false);
  });

  it('produces snapshots with the model shapes', () => {
    const { ctl } = setup();
    ctl.step();
    const snap = ctl.snapshot()!;
    expect(snap.weights.map((w) => w.length)).toEqual([63 * 64, 64 * 32, 32 * 4]);
    expect(snap.sampleActivations.map((a) => a.length)).toEqual([63, 64, 32, 4]);
    expect(snap.gradNorms).toHaveLength(3);
    expect(snap.histograms).toHaveLength(3);
    // Copies, so they can be transferred without detaching the model's buffers.
    expect(snap.weights[0]!.buffer).not.toBe(ctl.currentModel!.layers[0]!.W.data.buffer);
  });

  it('exports, loads and resets to the loaded model', () => {
    const { ctl, data } = setup();
    for (let i = 0; i < 30; i++) ctl.step();
    const json = ctl.exportModel();
    const other = new TrainController(() => {});
    other.loadModel(json);
    other.setData(data.X, data.y, data.sessionIds);
    const a = ctl.currentModel!.predict(data.X.subarray(0, 63));
    const b = other.currentModel!.predict(data.X.subarray(0, 63));
    expect(Array.from(b)).toEqual(Array.from(a));
    for (let i = 0; i < 10; i++) other.step();
    other.reset();
    expect(Array.from(other.currentModel!.predict(data.X.subarray(0, 63)))).toEqual(Array.from(a));
  });

  it('freezes the first layer when asked', () => {
    const { ctl } = setup();
    ctl.configure({ ...DEFAULT_TRAIN_UI_CONFIG, freezeFirst: true });
    const before = ctl.currentModel!.layers[0]!.W.data.slice();
    for (let i = 0; i < 5; i++) ctl.step();
    expect(Array.from(ctl.currentModel!.layers[0]!.W.data)).toEqual(Array.from(before));
  });

  it('rejects labels the model does not know', () => {
    const msgs: WorkerToUi[] = [];
    const ctl = new TrainController((m) => msgs.push(m));
    ctl.init(defaultArch(2), 1, ['A', 'B']);
    const d = synthetic();
    ctl.setData(d.X, d.y, d.sessionIds);
    expect(ctl.currentStatus).toBe('empty');
    expect(msgs.some((m) => m.type === 'error')).toBe(true);
  });
});
