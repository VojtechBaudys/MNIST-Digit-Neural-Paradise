/**
 * Pretrains the ISL base model in Node with the app's own engine:
 * 1. leave-one-signer-out evaluation (per-signer accuracy, mean ± std),
 * 2. a final model trained on every signer, written in the engine's model JSON format.
 *
 *   npm run pretrain -- --data data/interim/isl.hnds --metrics-md data/interim/metrics.md
 *
 * The dataset comes from `scripts/build-dataset.ts`. Only ship the resulting weights once the
 * dataset licence allows it (see docs/DATA.md).
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { performance } from 'node:perf_hooks';
import { parseArgs } from 'node:util';
import { DEFAULT_NORMALIZE_CONFIG } from '../src/features/normalize';
import { readDatasetFile } from './lib/dataset-file';
import {
  DEFAULT_PRETRAIN_OPTIONS,
  type PretrainOptions,
  metricsMarkdown,
  runLoso,
  trainFinalModel,
} from './lib/loso';

const D = DEFAULT_PRETRAIN_OPTIONS;
const DEFAULT_OUT = 'public/data/isl-base.json';

const USAGE = `Usage: npm run pretrain -- --data <dataset.hnds> [options]

  --data <file>        binary dataset from scripts/build-dataset.ts (required)
  --out <file>         model JSON to write (default ${DEFAULT_OUT})
  --metrics-md <file>  also write the LOSO metrics table as Markdown
  --epochs <n>         epochs per training run (default ${D.epochs})
  --lr <x>             Adam learning rate (default ${D.lr})
  --batch <n>          batch size (default ${D.batchSize})
  --l2 <x>             L2 weight decay (default ${D.l2})
  --seed <n>           seed for init and shuffling (default ${D.seed})
  --skip-loso          only train and write the final model`;

function numberFlag(name: string, text: string, kind: 'positive' | 'positive-int' | 'non-negative'): number {
  const v = Number(text);
  const ok =
    Number.isFinite(v) &&
    (kind === 'non-negative' ? v >= 0 : v > 0) &&
    (kind !== 'positive-int' || Number.isInteger(v));
  if (!ok)
    throw new Error(`--${name} must be a ${kind === 'positive-int' ? 'positive integer' : `${kind} number`}`);
  return v;
}

async function main(): Promise<number> {
  const { values } = parseArgs({
    options: {
      data: { type: 'string' },
      out: { type: 'string', default: DEFAULT_OUT },
      'metrics-md': { type: 'string' },
      epochs: { type: 'string', default: String(D.epochs) },
      lr: { type: 'string', default: String(D.lr) },
      batch: { type: 'string', default: String(D.batchSize) },
      l2: { type: 'string', default: String(D.l2) },
      seed: { type: 'string', default: String(D.seed) },
      'skip-loso': { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help || !values.data) {
    console.log(USAGE);
    return values.help ? 0 : 2;
  }
  const opts: PretrainOptions = {
    epochs: numberFlag('epochs', values.epochs, 'positive-int'),
    lr: numberFlag('lr', values.lr, 'positive'),
    batchSize: numberFlag('batch', values.batch, 'positive-int'),
    l2: numberFlag('l2', values.l2, 'non-negative'),
    seed: numberFlag('seed', values.seed, 'non-negative'),
  };
  if (!Number.isInteger(opts.seed)) throw new Error('--seed must be an integer');

  const ds = await readDatasetFile(values.data);
  if (JSON.stringify(ds.normalizeCfg) !== JSON.stringify({ ...DEFAULT_NORMALIZE_CONFIG })) {
    throw new Error(
      `dataset was normalized with ${JSON.stringify(ds.normalizeCfg)}, ` +
        `but the app uses ${JSON.stringify(DEFAULT_NORMALIZE_CONFIG)}; rebuild it`,
    );
  }
  console.log(
    `${ds.labels.length} samples, ${ds.signers.length} signers, ${ds.classes.length} classes; ` +
      `epochs ${opts.epochs}, lr ${opts.lr}, batch ${opts.batchSize}, l2 ${opts.l2}, seed ${opts.seed}`,
  );

  if (!values['skip-loso']) {
    const t0 = performance.now();
    const result = runLoso(ds, opts, (f, i, total) =>
      console.log(
        `  fold ${i + 1}/${total}: held out ${f.signer}, acc ${(f.acc * 100).toFixed(1)} % (${f.testSamples} samples)`,
      ),
    );
    console.log(`LOSO done in ${((performance.now() - t0) / 1000).toFixed(1)} s\n`);
    const md = metricsMarkdown(result, ds, opts);
    console.log(md);
    const mdPath = values['metrics-md'];
    if (mdPath) {
      await mkdir(dirname(mdPath), { recursive: true });
      await writeFile(mdPath, md);
      console.log(`metrics written to ${mdPath}`);
    }
  }

  const json = trainFinalModel(ds, opts);
  await mkdir(dirname(values.out), { recursive: true });
  await writeFile(values.out, `${JSON.stringify(json)}\n`);
  console.log(`final model (all signers) written to ${values.out}`);
  return 0;
}

main().then(
  (code) => {
    process.exitCode = code;
  },
  (err: unknown) => {
    console.error(err instanceof Error ? err.message : err);
    process.exitCode = 1;
  },
);
