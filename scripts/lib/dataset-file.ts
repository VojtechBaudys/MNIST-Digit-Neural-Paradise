/**
 * Node file I/O around `dataset-bin.ts`: stream the extraction JSONL, build the binary dataset
 * and read it back. Scripts only.
 */
import { createReadStream } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { createInterface } from 'node:readline';
import {
  type BinDataset,
  type BuildOptions,
  type BuildStats,
  type LandmarkRecord,
  buildDataset,
  decodeDataset,
  encodeDataset,
  parseRecord,
} from './dataset-bin';

export interface JsonlResult {
  records: LandmarkRecord[];
  /** Lines that failed to parse, with their 1-based line number. */
  malformed: { line: number; error: string }[];
}

/** Reads a JSONL file line by line; blank lines are ignored, malformed ones collected. */
export async function readJsonl(path: string): Promise<JsonlResult> {
  const result: JsonlResult = { records: [], malformed: [] };
  const lines = createInterface({ input: createReadStream(path, 'utf8'), crlfDelay: Infinity });
  let lineNo = 0;
  for await (const line of lines) {
    lineNo++;
    if (line.trim() === '') continue;
    try {
      result.records.push(parseRecord(line));
    } catch (err) {
      result.malformed.push({ line: lineNo, error: err instanceof Error ? err.message : String(err) });
    }
  }
  return result;
}

export interface BuildFileResult {
  dataset: BinDataset;
  stats: BuildStats;
  malformed: JsonlResult['malformed'];
  bytes: number;
}

/** JSONL in, binary dataset out. Creates the output folder if needed. */
export async function buildDatasetFile(
  inPath: string,
  outPath: string,
  options: BuildOptions,
): Promise<BuildFileResult> {
  const { records, malformed } = await readJsonl(inPath);
  const { dataset, stats } = buildDataset(records, options);
  const bytes = encodeDataset(dataset);
  await mkdir(dirname(outPath), { recursive: true });
  await writeFile(outPath, bytes);
  return { dataset, stats, malformed, bytes: bytes.length };
}

export async function readDatasetFile(path: string): Promise<BinDataset> {
  const buf = await readFile(path);
  return decodeDataset(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
}
