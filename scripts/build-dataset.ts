/**
 * Builds the compact binary training set from the landmark JSONL written by
 * `scripts/extract_landmarks.py`, using the app's own `normalize()` (world landmarks,
 * DEFAULT_NORMALIZE_CONFIG). The binary format is documented in `scripts/lib/dataset-bin.ts`.
 *
 *   npm run build-dataset -- --in data/interim/landmarks.jsonl --out data/interim/isl.hnds
 */
import { parseArgs } from 'node:util';
import { DEFAULT_RECORDER_OPTIONS } from '../src/data/recorder';
import { buildDatasetFile } from './lib/dataset-file';

const USAGE = `Usage: npm run build-dataset -- --in <landmarks.jsonl> --out <dataset.hnds> [--dedupe <rms>]

  --in      JSONL from scripts/extract_landmarks.py
  --out     binary dataset to write (keep it under data/interim/, which is gitignored)
  --dedupe  drop a frame whose RMS distance to the previous kept frame of the same signer
            and label is below this (default ${DEFAULT_RECORDER_OPTIONS.minDistance}, 0 keeps every frame)`;

async function main(): Promise<number> {
  const { values } = parseArgs({
    options: {
      in: { type: 'string' },
      out: { type: 'string' },
      dedupe: { type: 'string', default: String(DEFAULT_RECORDER_OPTIONS.minDistance) },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help || !values.in || !values.out) {
    console.log(USAGE);
    return values.help ? 0 : 2;
  }
  const threshold = Number(values.dedupe);
  if (!Number.isFinite(threshold) || threshold < 0) {
    console.error('--dedupe must be a non-negative number');
    return 2;
  }

  const { dataset, stats, malformed, bytes } = await buildDatasetFile(values.in, values.out, {
    dedupeThreshold: threshold,
  });

  console.log(
    `${stats.records} records read, ${stats.kept} samples written to ${values.out} (${bytes} bytes)`,
  );
  console.log(
    `skipped: ${malformed.length} malformed, ${stats.unknownLabel} unknown label, ` +
      `${stats.degenerate} degenerate, ${stats.duplicates} near-duplicates (rms < ${threshold})`,
  );
  for (const m of malformed.slice(0, 5)) console.log(`  line ${m.line}: ${m.error}`);
  if (Object.keys(stats.unknownLabels).length > 0) {
    console.log(`unknown labels: ${JSON.stringify(stats.unknownLabels)}`);
  }
  console.log(`signers (${dataset.signers.length}): ${JSON.stringify(stats.perSigner)}`);
  console.log(`classes: ${JSON.stringify(stats.perClass)}`);
  return stats.kept > 0 ? 0 : 1;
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
