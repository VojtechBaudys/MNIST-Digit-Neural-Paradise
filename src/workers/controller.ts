/**
 * The training state machine behind train.worker.ts. It has no worker or DOM
 * dependencies, so it is unit-tested directly in Node.
 */
import {
  confusionMatrix,
  createOptimizer,
  defaultArch,
  deserializeModel,
  gradientNorms,
  mat,
  perClassMetrics,
  Rng,
  Sequential,
  serializeModel,
  TrainSession,
  weightHistograms,
  type Arch,
  type Dataset,
  type JsonValue,
  type StepResult,
} from '../engine';
import { splitBySession } from '../data/trainingSet';
import {
  DEFAULT_TRAIN_UI_CONFIG,
  type EpochEndMsg,
  type ProgressMsg,
  type SnapshotMsg,
  type StateMsg,
  type TrainStatus,
  type TrainUiConfig,
  type WorkerToUi,
} from './protocol';

const FEATURES = 63;

function subset(X: Float32Array, y: Uint16Array, rows: readonly number[]): Dataset {
  const data = new Float32Array(rows.length * FEATURES);
  const labels = new Uint16Array(rows.length);
  rows.forEach((r, i) => {
    data.set(X.subarray(r * FEATURES, (r + 1) * FEATURES), i * FEATURES);
    labels[i] = y[r]!;
  });
  return { X: mat(rows.length, FEATURES, data), y: labels };
}

export class TrainController {
  private model: Sequential | null = null;
  /** Serialized starting point for `reset` (a loaded base model), or null for fresh init. */
  private baseJson: string | null = null;
  private normalizeCfg: JsonValue = null;
  private arch: Arch | null = null;
  private seed = 1;
  private classes: string[] = [];
  private config: TrainUiConfig = { ...DEFAULT_TRAIN_UI_CONFIG };
  private X: Float32Array = new Float32Array(0);
  private y: Uint16Array = new Uint16Array(0);
  private sessionIds: string[] = [];
  private trainRows: number[] = [];
  private valRows: number[] = [];
  private valSessions = 0;
  private session: TrainSession | null = null;
  private status: TrainStatus = 'empty';
  private lastBatch: StepResult['batch'] | null = null;
  private lastEpoch: StepResult['epoch'] = null;

  constructor(private readonly emit: (msg: WorkerToUi) => void) {}

  get currentStatus(): TrainStatus {
    return this.status;
  }

  get currentModel(): Sequential | null {
    return this.model;
  }

  init(arch: Arch, seed: number, classes: string[]): void {
    this.arch = arch;
    this.seed = seed;
    this.classes = [...classes];
    this.baseJson = null;
    this.normalizeCfg = null;
    this.model = new Sequential(arch, seed);
    this.invalidate();
  }

  loadModel(json: string): void {
    const loaded = deserializeModel(json);
    this.model = loaded.model;
    this.arch = loaded.model.arch;
    this.seed = loaded.seed;
    this.classes = loaded.classes;
    this.normalizeCfg = loaded.normalizeCfg;
    this.baseJson = json;
    this.invalidate();
  }

  setData(X: Float32Array, y: Uint16Array, sessionIds: string[]): void {
    if (X.length !== y.length * FEATURES || sessionIds.length !== y.length) {
      throw new Error('setData: X, y and sessionIds do not match');
    }
    this.X = X;
    this.y = y;
    this.sessionIds = sessionIds;
    this.invalidate();
  }

  configure(config: TrainUiConfig): void {
    this.config = { ...config };
    this.invalidate();
  }

  /** Re-initializes the model (or reloads the base model) and drops training progress. */
  reset(): void {
    if (this.baseJson) this.loadModel(this.baseJson);
    else if (this.arch) this.init(this.arch, this.config.seed, this.classes);
    else this.invalidate();
  }

  /** Trains one mini-batch. Returns false when there is nothing (left) to do. */
  step(): boolean {
    const session = this.ensureSession();
    if (!session) return false;
    const r = session.step();
    if (!r) return false;
    this.lastBatch = r.batch;
    if (r.epoch) {
      this.lastEpoch = r.epoch;
      this.emitEpochEnd();
    }
    if (r.done) {
      this.setStatus('done');
      this.emit({ type: 'done', reason: session.stopReason ?? 'epochs' });
    }
    return !r.done;
  }

  setRunning(running: boolean): void {
    if (this.status === 'done' || this.status === 'empty') return;
    this.setStatus(running ? 'running' : 'paused');
  }

  progress(): ProgressMsg | null {
    const b = this.lastBatch;
    if (!b) return null;
    return {
      type: 'progress',
      epoch: b.epoch,
      batch: b.batch,
      batchesPerEpoch: b.batchesPerEpoch,
      step: b.step,
      loss: b.loss,
      acc: b.acc,
      valLoss: this.lastEpoch?.valLoss ?? null,
      valAcc: this.lastEpoch?.valAcc ?? null,
      lr: b.lr,
    };
  }

  snapshot(): SnapshotMsg | null {
    const model = this.model;
    if (!model) return null;
    const probeRow = this.valRows[0] ?? this.trainRows[0];
    const sampleActivations: Float32Array[] = [];
    if (probeRow !== undefined) {
      const x = this.X.slice(probeRow * FEATURES, (probeRow + 1) * FEATURES);
      sampleActivations.push(x);
      // Inference forward pass; copy each layer's cached output.
      model.forward(mat(1, FEATURES, x));
      for (const layer of model.layers)
        if (layer.a) sampleActivations.push(layer.a.data.slice(0, layer.units));
    }
    return {
      type: 'snapshot',
      step: this.lastBatch?.step ?? 0,
      weights: model.layers.map((l) => l.W.data.slice()),
      biases: model.layers.map((l) => l.b.slice()),
      grads: model.layers.map((l) => l.dW.data.slice()),
      gradNorms: gradientNorms(model),
      histograms: weightHistograms(model, 24).map((h) => ({
        min: h.min,
        max: h.max,
        counts: Array.from(h.counts),
      })),
      sampleActivations,
    };
  }

  exportModel(): string {
    if (!this.model) throw new Error('No model to export');
    return JSON.stringify(
      serializeModel(this.model, { classes: this.classes, normalizeCfg: this.normalizeCfg, seed: this.seed }),
    );
  }

  state(): StateMsg {
    return {
      type: 'state',
      status: this.status,
      classes: this.classes,
      trainRows: this.trainRows.length,
      valRows: this.valRows.length,
      valSessions: this.valSessions,
      paramCount: this.model?.paramCount ?? 0,
      arch: this.arch,
    };
  }

  private setStatus(status: TrainStatus): void {
    if (status === this.status) return;
    this.status = status;
    this.emit(this.state());
  }

  private invalidate(): void {
    this.session = null;
    this.lastBatch = null;
    this.lastEpoch = null;
    const split = splitBySession(this.y, this.sessionIds, this.config.valFraction, () =>
      this.splitRng.next(),
    );
    this.trainRows = split.train;
    this.valRows = split.val;
    this.valSessions = split.valSessions.length;
    const ready = this.model !== null && this.trainRows.length > 0;
    this.status = ready ? 'ready' : 'empty';
    if (this.model && this.y.some((c) => c >= this.model!.numClasses)) {
      this.status = 'empty';
      this.emit({ type: 'error', message: 'The data has classes the model does not know.' });
    }
    this.emit(this.state());
  }

  private get splitRng(): Rng {
    this.rngCache ??= new Rng(this.config.seed);
    return this.rngCache;
  }
  private rngCache: Rng | null = null;

  private ensureSession(): TrainSession | null {
    if (this.status === 'empty' || this.status === 'done' || !this.model) return null;
    if (!this.session) {
      this.rngCache = null;
      const c = this.config;
      this.model.layers.forEach((_, i) => this.model!.freezeLayer(i, false));
      if (c.freezeFirst && this.model.layers.length > 1) this.model.freezeLayer(0, true);
      const val = this.valRows.length > 0 ? subset(this.X, this.y, this.valRows) : null;
      this.session = new TrainSession(
        this.model,
        subset(this.X, this.y, this.trainRows),
        {
          epochs: c.epochs,
          batchSize: c.batch,
          seed: c.seed,
          earlyStopping: c.patience > 0 ? { patience: c.patience, monitor: val ? 'valLoss' : 'loss' } : null,
        },
        {
          val,
          optimizer: createOptimizer({
            type: c.optimizer,
            lr: c.lr,
            l2: c.l2,
            ...(c.optimizer === 'momentum' ? { momentum: 0.9 } : {}),
          }),
        },
      );
    }
    return this.session;
  }

  private emitEpochEnd(): void {
    const model = this.model;
    const e = this.lastEpoch;
    if (!model || !e) return;
    const on = this.valRows.length > 0 ? 'val' : 'train';
    const rows = on === 'val' ? this.valRows : this.trainRows;
    const data = subset(this.X, this.y, rows);
    const pred = model.predictClasses(data.X);
    const k = model.numClasses;
    const cm = confusionMatrix(data.y, pred, k);
    const pc = perClassMetrics(cm);
    const msg: EpochEndMsg = {
      type: 'epochEnd',
      epoch: e.epoch,
      loss: e.loss,
      acc: e.acc,
      valLoss: e.valLoss,
      valAcc: e.valAcc,
      on,
      confusion: cm.counts.slice(),
      numClasses: k,
      precision: Array.from(pc.precision),
      recall: Array.from(pc.recall),
      support: Array.from(pc.support),
      evalRows: Int32Array.from(rows),
      evalTrue: Int32Array.from(data.y),
      evalPred: pred.slice(),
    };
    this.emit(msg);
  }
}

export { defaultArch };
