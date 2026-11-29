/**
 * Mini-batch training loop.
 *
 * `TrainSession` is steppable: each `step()` trains on exactly one mini-batch and reports when an
 * epoch ends, so a worker can implement start / pause / single-step by deciding when to call it.
 * `run()` and `train()` are conveniences that step until done.
 *
 * The validation set is passed in explicitly; splitting (by recording session) happens elsewhere.
 * Reported epoch `loss`/`acc` are running means over that epoch's training batches (computed with
 * dropout active, as the batches were trained); `valLoss`/`valAcc` are full inference-mode passes.
 */
import { softmaxCrossEntropy } from './losses';
import { EVAL_CHUNK, type Sequential, forEachChunk } from './model';
import { type Optimizer, type OptimizerConfig, createOptimizer, defaultOptimizerConfig } from './optimizers';
import { Rng, deriveSeed, shuffleInPlace } from './rng';
import { type Mat, argmaxRow, zeros } from './tensor';

export interface Dataset {
  /** One sample per row. */
  X: Mat;
  /** Class index per row (e.g. Uint16Array, Int32Array or number[]). */
  y: ArrayLike<number>;
}

export type Monitor = 'loss' | 'acc' | 'valLoss' | 'valAcc';

export interface EarlyStoppingConfig {
  /** Epochs without improvement before stopping. */
  patience: number;
  /** Minimum change that counts as an improvement. Default 0. */
  minDelta?: number;
  /** Metric to watch. Default `valLoss` when a validation set is given, else `loss`. */
  monitor?: Monitor;
  /** Restore the weights from the best epoch when stopping early. Default true. */
  restoreBest?: boolean;
}

export interface TrainConfig {
  epochs: number;
  /** Default 32. */
  batchSize?: number;
  /** Default Adam, lr 1e-3, L2 1e-4. */
  optimizer?: OptimizerConfig;
  /** Seed for shuffling. Default: the model's seed. */
  seed?: number;
  /** Shuffle every epoch. Default true. */
  shuffle?: boolean;
  earlyStopping?: EarlyStoppingConfig | null;
}

export interface BatchInfo {
  /** 0-based epoch this batch belongs to. */
  epoch: number;
  /** 0-based batch index within the epoch. */
  batch: number;
  batchesPerEpoch: number;
  /** Total optimizer steps taken so far, including this one. */
  step: number;
  batchSize: number;
  loss: number;
  acc: number;
  /** Learning rate used for this step. */
  lr: number;
}

export interface EpochInfo {
  /** 0-based epoch index. */
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number | null;
  valAcc: number | null;
  /** Whether this epoch is the best so far for the early-stopping monitor. */
  best: boolean;
}

export interface StepResult {
  batch: BatchInfo;
  /** Set when this step completed an epoch. */
  epoch: EpochInfo | null;
  /** True once training has finished (epochs reached, early stop, or `stop()`). */
  done: boolean;
}

export type StopReason = 'epochs' | 'earlyStopping' | 'stopped';

export interface TrainCallbacks {
  onBatch?(info: BatchInfo): void;
  /** Return `false` to stop training after this epoch. */
  onEpoch?(info: EpochInfo): void | boolean;
}

export interface TrainResult {
  history: EpochInfo[];
  steps: number;
  stopReason: StopReason | null;
  /** Epoch with the best monitored value (or the last epoch without early stopping). */
  bestEpoch: number | null;
}

export interface TrainSessionOptions {
  val?: Dataset | null;
  callbacks?: TrainCallbacks;
  /** Use an existing optimizer (e.g. to keep Adam state across sessions) instead of `config.optimizer`. */
  optimizer?: Optimizer;
}

export interface EvalResult {
  loss: number;
  acc: number;
}

/** Mean loss and accuracy of `model` on `data` in inference mode (no dropout). */
export function evaluate(model: Sequential, data: Dataset): EvalResult {
  const n = data.X.rows;
  if (n === 0) return { loss: NaN, acc: NaN };
  let lossSum = 0;
  let correct = 0;
  const labels = new Int32Array(Math.min(n, EVAL_CHUNK));
  forEachChunk(data.X, EVAL_CHUNK, (view, start) => {
    const lab = labels.subarray(0, view.rows);
    for (let r = 0; r < view.rows; r++) lab[r] = data.y[start + r] as number;
    const logits = model.forward(view, false);
    lossSum += softmaxCrossEntropy(logits, lab, model.probBuffer(view.rows)) * view.rows;
    for (let r = 0; r < view.rows; r++) if (argmaxRow(logits, r) === lab[r]) correct++;
  });
  return { loss: lossSum / n, acc: correct / n };
}

interface BatchBuffers {
  X: Mat;
  y: Int32Array;
  dLdz: Mat;
}

export class TrainSession {
  readonly model: Sequential;
  readonly optimizer: Optimizer;
  readonly batchSize: number;
  readonly epochs: number;
  readonly batchesPerEpoch: number;
  readonly history: EpochInfo[] = [];

  private readonly train: Dataset;
  private readonly val: Dataset | null;
  private readonly callbacks: TrainCallbacks;
  private readonly shuffle: boolean;
  private readonly rng: Rng;
  private readonly order: Int32Array;
  private readonly buffers = new Map<number, BatchBuffers>();
  private readonly early: Required<EarlyStoppingConfig> | null;
  private readonly monitorMode: 'min' | 'max';

  private epochIndex = 0;
  private batchIndex = 0;
  private steps = 0;
  private epochLossSum = 0;
  private epochCorrect = 0;
  private epochSeen = 0;
  private bestValue: number | null = null;
  private bestEpochIndex: number | null = null;
  private bestWeights: Float32Array | null = null;
  private wait = 0;
  private reason: StopReason | null = null;

  constructor(model: Sequential, train: Dataset, config: TrainConfig, options: TrainSessionOptions = {}) {
    const n = train.X.rows;
    if (n === 0) throw new Error('TrainSession: empty training set');
    if (train.y.length !== n) throw new Error('TrainSession: X and y have different lengths');
    if (train.X.cols !== model.inputs) throw new Error('TrainSession: feature count does not match model');
    const val = options.val && options.val.X.rows > 0 ? options.val : null;
    if (val && val.y.length !== val.X.rows) throw new Error('TrainSession: val X and y differ in length');
    const batchSize = config.batchSize ?? 32;
    if (!(batchSize >= 1 && Number.isInteger(batchSize))) throw new Error('TrainSession: bad batch size');
    if (!(config.epochs >= 1 && Number.isInteger(config.epochs))) throw new Error('TrainSession: bad epochs');

    this.model = model;
    this.train = train;
    this.val = val;
    this.callbacks = options.callbacks ?? {};
    this.optimizer = options.optimizer ?? createOptimizer(config.optimizer ?? defaultOptimizerConfig());
    this.batchSize = Math.min(batchSize, n);
    this.epochs = config.epochs;
    this.batchesPerEpoch = Math.ceil(n / this.batchSize);
    this.shuffle = config.shuffle ?? true;
    this.rng = new Rng(deriveSeed(config.seed ?? model.seed, 2));
    this.order = Int32Array.from({ length: n }, (_, i) => i);

    const es = config.earlyStopping;
    if (es) {
      const monitor = es.monitor ?? (val ? 'valLoss' : 'loss');
      if ((monitor === 'valLoss' || monitor === 'valAcc') && !val) {
        throw new Error(`TrainSession: early stopping on ${monitor} needs a validation set`);
      }
      this.early = {
        patience: es.patience,
        minDelta: es.minDelta ?? 0,
        monitor,
        restoreBest: es.restoreBest ?? true,
      };
      this.monitorMode = monitor === 'loss' || monitor === 'valLoss' ? 'min' : 'max';
    } else {
      this.early = null;
      this.monitorMode = 'min';
    }
  }

  /** 0-based epoch the next step belongs to. */
  get epoch(): number {
    return this.epochIndex;
  }

  /** Optimizer steps taken so far. */
  get stepCount(): number {
    return this.steps;
  }

  get done(): boolean {
    return this.reason !== null;
  }

  get stopReason(): StopReason | null {
    return this.reason;
  }

  /** Requests a stop; takes effect immediately (no further steps). */
  stop(): void {
    if (!this.reason) this.reason = 'stopped';
  }

  private buffersFor(rows: number): BatchBuffers {
    let buf = this.buffers.get(rows);
    if (!buf) {
      buf = {
        X: zeros(rows, this.train.X.cols),
        y: new Int32Array(rows),
        dLdz: zeros(rows, this.model.numClasses),
      };
      this.buffers.set(rows, buf);
    }
    return buf;
  }

  /** Trains on one mini-batch. Returns null when training is already done. */
  step(): StepResult | null {
    if (this.reason) return null;
    const n = this.train.X.rows;
    const cols = this.train.X.cols;
    if (this.batchIndex === 0 && this.shuffle) shuffleInPlace(this.order, this.rng);

    const start = this.batchIndex * this.batchSize;
    const rows = Math.min(this.batchSize, n - start);
    const buf = this.buffersFor(rows);
    const src = this.train.X.data;
    for (let r = 0; r < rows; r++) {
      const idx = this.order[start + r] as number;
      buf.X.data.set(src.subarray(idx * cols, (idx + 1) * cols), r * cols);
      buf.y[r] = this.train.y[idx] as number;
    }

    const logits = this.model.forward(buf.X, true);
    const loss = softmaxCrossEntropy(logits, buf.y, this.model.probBuffer(rows), buf.dLdz);
    let correct = 0;
    for (let r = 0; r < rows; r++) if (argmaxRow(logits, r) === buf.y[r]) correct++;
    this.model.backward(buf.dLdz);
    const lr = this.optimizer.currentLr();
    this.optimizer.step(this.model.params());
    this.steps++;

    this.epochLossSum += loss * rows;
    this.epochCorrect += correct;
    this.epochSeen += rows;

    const batch: BatchInfo = {
      epoch: this.epochIndex,
      batch: this.batchIndex,
      batchesPerEpoch: this.batchesPerEpoch,
      step: this.steps,
      batchSize: rows,
      loss,
      acc: correct / rows,
      lr,
    };
    this.callbacks.onBatch?.(batch);

    this.batchIndex++;
    let epoch: EpochInfo | null = null;
    if (this.batchIndex >= this.batchesPerEpoch) epoch = this.finishEpoch();
    return { batch, epoch, done: this.done };
  }

  private finishEpoch(): EpochInfo {
    const valRes = this.val ? evaluate(this.model, this.val) : null;
    const info: EpochInfo = {
      epoch: this.epochIndex,
      loss: this.epochLossSum / this.epochSeen,
      acc: this.epochCorrect / this.epochSeen,
      valLoss: valRes ? valRes.loss : null,
      valAcc: valRes ? valRes.acc : null,
      best: false,
    };
    this.epochLossSum = 0;
    this.epochCorrect = 0;
    this.epochSeen = 0;
    this.batchIndex = 0;
    this.epochIndex++;

    if (this.early) {
      const value = info[this.early.monitor] as number;
      const improved =
        this.bestValue === null ||
        (this.monitorMode === 'min'
          ? value < this.bestValue - this.early.minDelta
          : value > this.bestValue + this.early.minDelta);
      if (improved) {
        this.bestValue = value;
        this.bestEpochIndex = info.epoch;
        this.wait = 0;
        info.best = true;
        if (this.early.restoreBest) this.bestWeights = this.model.getWeights(this.bestWeights ?? undefined);
      } else if (++this.wait >= this.early.patience) {
        this.reason = 'earlyStopping';
        if (this.early.restoreBest && this.bestWeights) this.model.setWeights(this.bestWeights);
      }
    } else {
      this.bestEpochIndex = info.epoch;
      info.best = true;
    }

    this.history.push(info);
    if (this.callbacks.onEpoch?.(info) === false && !this.reason) this.reason = 'stopped';
    if (!this.reason && this.epochIndex >= this.epochs) this.reason = 'epochs';
    return info;
  }

  /** Steps until the current epoch ends. Returns its summary, or null if already done. */
  runEpoch(): EpochInfo | null {
    while (!this.reason) {
      const res = this.step();
      if (res?.epoch) return res.epoch;
    }
    return null;
  }

  /** Steps until training is done. */
  run(): TrainResult {
    while (!this.reason) this.step();
    return this.result();
  }

  result(): TrainResult {
    return {
      history: this.history,
      steps: this.steps,
      stopReason: this.reason,
      bestEpoch: this.bestEpochIndex,
    };
  }
}

/** Trains `model` to completion. */
export function train(
  model: Sequential,
  data: Dataset,
  config: TrainConfig,
  options: TrainSessionOptions = {},
): TrainResult {
  return new TrainSession(model, data, config, options).run();
}

/** Default hyperparameters from the plan: batch 32, Adam with lr 1e-3 and L2 1e-4. */
export function defaultTrainConfig(epochs = 50): TrainConfig {
  return { epochs, batchSize: 32, optimizer: defaultOptimizerConfig() };
}
