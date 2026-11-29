/**
 * Messages between the UI thread and train.worker.ts. A plain discriminated union over
 * postMessage (no Comlink). Large arrays are sent as transferable buffers.
 */
import type { Arch, OptimizerType } from '../engine';

export interface TrainUiConfig {
  optimizer: OptimizerType;
  lr: number;
  batch: number;
  epochs: number;
  l2: number;
  /** Share of each class's recording sessions held out for validation (split by session). */
  valFraction: number;
  /** Freeze the first layer (useful when fine-tuning a base model). */
  freezeFirst: boolean;
  /** Stop after this many epochs without validation improvement. 0 = off. */
  patience: number;
  seed: number;
}

export const DEFAULT_TRAIN_UI_CONFIG: TrainUiConfig = {
  optimizer: 'adam',
  lr: 1e-3,
  batch: 32,
  epochs: 60,
  l2: 1e-4,
  valFraction: 0.25,
  freezeFirst: false,
  patience: 0,
  seed: 1,
};

export type UiToWorker =
  | { type: 'init'; arch: Arch; seed: number; classes: string[] }
  | { type: 'loadModel'; json: string }
  | { type: 'setData'; X: Float32Array; y: Uint16Array; sessionIds: string[] }
  | { type: 'configure'; config: TrainUiConfig }
  | { type: 'start' }
  | { type: 'pause' }
  | { type: 'step' }
  | { type: 'reset' }
  | { type: 'exportModel' };

export type TrainStatus = 'empty' | 'ready' | 'running' | 'paused' | 'done';

export interface ProgressMsg {
  type: 'progress';
  epoch: number;
  batch: number;
  batchesPerEpoch: number;
  step: number;
  loss: number;
  acc: number;
  valLoss: number | null;
  valAcc: number | null;
  lr: number;
}

export interface HistogramData {
  min: number;
  max: number;
  counts: number[];
}

export interface SnapshotMsg {
  type: 'snapshot';
  step: number;
  /** Per layer: W (inputs × units, row-major). */
  weights: Float32Array[];
  biases: Float32Array[];
  /** Per layer: dL/dW of the last batch (same layout as weights). */
  grads: Float32Array[];
  gradNorms: number[];
  histograms: HistogramData[];
  /** Activations for one fixed probe sample: input, then each layer's output. */
  sampleActivations: Float32Array[];
}

export interface EpochEndMsg {
  type: 'epochEnd';
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number | null;
  valAcc: number | null;
  /** Evaluated on the validation set, or the training set when there is none. */
  on: 'val' | 'train';
  /** counts[true * k + pred] */
  confusion: Uint32Array;
  numClasses: number;
  precision: number[];
  recall: number[];
  support: number[];
  /** Row indices (into the X sent with setData) and predicted classes of the evaluated set. */
  evalRows: Int32Array;
  evalTrue: Int32Array;
  evalPred: Int32Array;
}

export interface StateMsg {
  type: 'state';
  status: TrainStatus;
  classes: string[];
  trainRows: number;
  valRows: number;
  valSessions: number;
  paramCount: number;
  arch: Arch | null;
}

export type WorkerToUi =
  | ProgressMsg
  | SnapshotMsg
  | EpochEndMsg
  | StateMsg
  | { type: 'done'; reason: 'epochs' | 'earlyStopping' | 'stopped' }
  | { type: 'model'; json: string }
  | { type: 'error'; message: string };

/** Buffers in a message that can be transferred instead of copied. */
export function transferablesOf(msg: WorkerToUi | UiToWorker): Transferable[] {
  switch (msg.type) {
    case 'snapshot':
      return [...msg.weights, ...msg.biases, ...msg.grads, ...msg.sampleActivations].map(
        (a) => a.buffer as ArrayBuffer,
      );
    case 'epochEnd':
      return [
        msg.confusion.buffer,
        msg.evalRows.buffer,
        msg.evalTrue.buffer,
        msg.evalPred.buffer,
      ] as ArrayBuffer[];
    case 'setData':
      return [msg.X.buffer, msg.y.buffer] as ArrayBuffer[];
    default:
      return [];
  }
}
