/**
 * Pure logic for `scripts/pretrain.ts`: leave-one-signer-out (LOSO) evaluation and the final
 * base-model training, with the same engine the app uses.
 *
 * LOSO: for every signer, train a fresh default model on all other signers and measure its
 * accuracy on the held-out signer. Frames of one signer are strongly correlated, so a random
 * split would report inflated accuracy; LOSO estimates how the model does on a new person.
 *
 * Scripts only: nothing in `src/` imports this file.
 */
import {
  type Dataset,
  type JsonValue,
  type ModelJson,
  type Sequential,
  TrainSession,
  createDefaultModel,
  evaluate,
  mat,
  serializeModel,
} from '../../src/engine/index';
import type { NormalizeConfig } from '../../src/features/normalize';
import type { BinDataset } from './dataset-bin';

export interface PretrainOptions {
  epochs: number;
  lr: number;
  batchSize: number;
  seed: number;
  /** L2 weight decay. */
  l2: number;
}

/** Defaults from docs/PLAN.md 2.2: Adam, lr 1e-3, batch 32, L2 1e-4. */
export const DEFAULT_PRETRAIN_OPTIONS: Readonly<PretrainOptions> = Object.freeze({
  epochs: 50,
  lr: 1e-3,
  batchSize: 32,
  seed: 1,
  l2: 1e-4,
});

/** Engine dataset made of the given rows. */
export function selectRows(ds: BinDataset, rows: readonly number[]): Dataset {
  const F = ds.featureLength;
  const data = new Float32Array(rows.length * F);
  const y = new Int32Array(rows.length);
  rows.forEach((r, i) => {
    data.set(ds.features.subarray(r * F, (r + 1) * F), i * F);
    y[i] = ds.labels[r] ?? 0;
  });
  return { X: mat(rows.length, F, data), y };
}

export interface Fold {
  /** Index into `ds.signers` of the held-out signer. */
  heldOut: number;
  trainRows: number[];
  testRows: number[];
}

/** One fold per signer that has samples. Needs at least two such signers. */
export function losoFolds(ds: BinDataset): Fold[] {
  const present = [...new Set(ds.signerIdx)].sort((a, b) => a - b);
  if (present.length < 2) throw new Error('LOSO needs samples from at least two signers');
  return present.map((heldOut) => {
    const trainRows: number[] = [];
    const testRows: number[] = [];
    ds.signerIdx.forEach((s, r) => (s === heldOut ? testRows : trainRows).push(r));
    return { heldOut, trainRows, testRows };
  });
}

/** Trains a fresh default architecture (63 → 64 → 32 → classes) on the given rows. */
export function trainOn(ds: BinDataset, rows: readonly number[], opts: PretrainOptions): Sequential {
  const model = createDefaultModel(opts.seed, ds.classes.length, ds.featureLength);
  new TrainSession(model, selectRows(ds, rows), {
    epochs: opts.epochs,
    batchSize: opts.batchSize,
    seed: opts.seed,
    optimizer: { type: 'adam', lr: opts.lr, l2: opts.l2 },
  }).run();
  return model;
}

export interface FoldResult {
  signer: string;
  /** Signers whose samples were used for training in this fold. */
  trainSigners: string[];
  trainSamples: number;
  testSamples: number;
  acc: number;
  loss: number;
}

export interface LosoResult {
  folds: FoldResult[];
  /** Mean of the per-signer accuracies (each signer weighs the same). */
  mean: number;
  /** Sample standard deviation of the per-signer accuracies (0 for a single fold). */
  std: number;
}

export function meanStd(values: readonly number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: NaN, std: NaN };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  if (values.length === 1) return { mean, std: 0 };
  const variance = values.reduce((a, v) => a + (v - mean) ** 2, 0) / (values.length - 1);
  return { mean, std: Math.sqrt(variance) };
}

export function runLoso(
  ds: BinDataset,
  opts: PretrainOptions,
  onFold?: (result: FoldResult, index: number, total: number) => void,
): LosoResult {
  const folds = losoFolds(ds);
  const results = folds.map((fold, i) => {
    const model = trainOn(ds, fold.trainRows, opts);
    const { acc, loss } = evaluate(model, selectRows(ds, fold.testRows));
    const trainSigners = [...new Set(fold.trainRows.map((r) => ds.signerIdx[r] ?? 0))]
      .sort((a, b) => a - b)
      .map((s) => ds.signers[s] ?? String(s));
    const result: FoldResult = {
      signer: ds.signers[fold.heldOut] ?? String(fold.heldOut),
      trainSigners,
      trainSamples: fold.trainRows.length,
      testSamples: fold.testRows.length,
      acc,
      loss,
    };
    onFold?.(result, i, folds.length);
    return result;
  });
  return { folds: results, ...meanStd(results.map((r) => r.acc)) };
}

function normalizeCfgJson(cfg: NormalizeConfig): JsonValue {
  return { version: cfg.version, source: cfg.source, mirrorLeft: cfg.mirrorLeft, rotate: cfg.rotate };
}

/** Trains on every sample and returns the model in the engine's JSON format. */
export function trainFinalModel(ds: BinDataset, opts: PretrainOptions): ModelJson {
  const rows = Array.from({ length: ds.labels.length }, (_, i) => i);
  const model = trainOn(ds, rows, opts);
  return serializeModel(model, {
    classes: [...ds.classes],
    normalizeCfg: normalizeCfgJson(ds.normalizeCfg),
    seed: opts.seed,
  });
}

const pct = (v: number): string => (Number.isFinite(v) ? `${(v * 100).toFixed(1)} %` : 'n/a');

/** Markdown summary of a LOSO run, ready to paste into docs/DATA.md. */
export function metricsMarkdown(result: LosoResult, ds: BinDataset, opts: PretrainOptions): string {
  const lines = [
    `Leave-one-signer-out, ${ds.labels.length} samples, ${ds.signers.length} signers, ` +
      `${ds.classes.length} classes. Default architecture, Adam lr ${opts.lr}, batch ${opts.batchSize}, ` +
      `L2 ${opts.l2}, ${opts.epochs} epochs, seed ${opts.seed}.`,
    '',
    '| Held-out signer | Train samples | Test samples | Accuracy |',
    '|---|---:|---:|---:|',
    ...result.folds.map((f) => `| ${f.signer} | ${f.trainSamples} | ${f.testSamples} | ${pct(f.acc)} |`),
    `| **Mean ± std** | | | **${pct(result.mean)} ± ${pct(result.std)}** |`,
  ];
  return lines.join('\n') + '\n';
}
