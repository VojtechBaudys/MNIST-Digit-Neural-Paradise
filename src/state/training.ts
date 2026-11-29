import { create } from 'zustand';
import type { Arch } from '../engine';
import {
  DEFAULT_TRAIN_UI_CONFIG,
  transferablesOf,
  type EpochEndMsg,
  type ProgressMsg,
  type SnapshotMsg,
  type StateMsg,
  type TrainUiConfig,
  type UiToWorker,
  type WorkerToUi,
} from '../workers/protocol';

export interface EpochPoint {
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number | null;
  valAcc: number | null;
}

interface TrainingState {
  config: TrainUiConfig;
  state: StateMsg | null;
  progress: ProgressMsg | null;
  snapshot: SnapshotMsg | null;
  lastEpoch: EpochEndMsg | null;
  history: EpochPoint[];
  gradHistory: number[][];
  error: string | null;
  /** Sample ids in the row order sent to the worker (for confusion-cell drill-down). */
  rowSampleIds: string[];
  setConfig: (patch: Partial<TrainUiConfig>) => void;
  init: (arch: Arch, seed: number, classes: string[]) => void;
  loadModel: (json: string) => void;
  setData: (X: Float32Array, y: Uint16Array, sessionIds: string[], sampleIds: string[]) => void;
  start: () => void;
  pause: () => void;
  step: () => void;
  reset: () => void;
  exportModel: () => Promise<string>;
}

let worker: Worker | null = null;
let pendingExport: ((json: string) => void) | null = null;

function send(msg: UiToWorker): void {
  worker ??= createWorker();
  worker.postMessage(msg, transferablesOf(msg));
}

function createWorker(): Worker {
  const w = new Worker(new URL('../workers/train.worker.ts', import.meta.url), { type: 'module' });
  w.onmessage = (e: MessageEvent<WorkerToUi>) => onMessage(e.data);
  w.onerror = (e) => useTraining.setState({ error: e.message || 'The training worker failed.' });
  return w;
}

function onMessage(msg: WorkerToUi): void {
  const set = useTraining.setState;
  switch (msg.type) {
    case 'state':
      set({ state: msg });
      break;
    case 'progress':
      set({ progress: msg });
      break;
    case 'snapshot':
      set((s) => ({
        snapshot: msg,
        gradHistory: msg.step > 0 ? [...s.gradHistory.slice(-299), msg.gradNorms] : s.gradHistory,
      }));
      break;
    case 'epochEnd':
      set((s) => ({
        lastEpoch: msg,
        history: [
          ...s.history,
          { epoch: msg.epoch, loss: msg.loss, acc: msg.acc, valLoss: msg.valLoss, valAcc: msg.valAcc },
        ],
      }));
      break;
    case 'done':
      break;
    case 'model':
      pendingExport?.(msg.json);
      pendingExport = null;
      break;
    case 'error':
      set({ error: msg.message });
      break;
  }
}

const clearRun = (): Partial<TrainingState> => ({
  progress: null,
  lastEpoch: null,
  history: [],
  gradHistory: [],
  error: null,
});

export const useTraining = create<TrainingState>((set, get) => ({
  config: { ...DEFAULT_TRAIN_UI_CONFIG },
  state: null,
  progress: null,
  snapshot: null,
  lastEpoch: null,
  history: [],
  gradHistory: [],
  error: null,
  rowSampleIds: [],
  setConfig(patch) {
    const config = { ...get().config, ...patch };
    set({ config, ...clearRun() });
    send({ type: 'configure', config });
  },
  init(arch, seed, classes) {
    set(clearRun());
    send({ type: 'init', arch, seed, classes });
  },
  loadModel(json) {
    set(clearRun());
    send({ type: 'loadModel', json });
  },
  setData(X, y, sessionIds, sampleIds) {
    set({ ...clearRun(), rowSampleIds: sampleIds });
    send({ type: 'configure', config: get().config });
    send({ type: 'setData', X, y, sessionIds });
  },
  start: () => send({ type: 'start' }),
  pause: () => send({ type: 'pause' }),
  step: () => send({ type: 'step' }),
  reset() {
    set(clearRun());
    send({ type: 'reset' });
  },
  exportModel: () =>
    new Promise<string>((resolve) => {
      pendingExport = resolve;
      send({ type: 'exportModel' });
    }),
}));
