import { describe, expect, it } from 'vitest';
import { normalize } from '../../src/features/normalize';
import {
  type BinDataset,
  DATASET_MAGIC,
  ISL_CLASSES,
  buildDataset,
  classIndex,
  decodeDataset,
  dedupeConsecutive,
  encodeDataset,
  parseRecord,
} from './dataset-bin';
import { syntheticRecords } from './synthetic';

function smallDataset(): BinDataset {
  const features = Float32Array.from({ length: 3 * 63 }, (_, i) => Math.sin(i) * 1e3 + i / 7);
  features[5] = -0;
  features[6] = 1e-40; // subnormal survives float32
  return {
    featureLength: 63,
    classes: ['A', 'B', 'none'],
    signers: ['p1', 'p2'],
    normalizeCfg: { version: 1, source: 'world', mirrorLeft: true, rotate: false },
    features,
    labels: Uint16Array.from([0, 2, 1]),
    signerIdx: Uint16Array.from([1, 0, 1]),
  };
}

describe('encodeDataset / decodeDataset', () => {
  it('round-trips exactly', () => {
    const ds = smallDataset();
    const bytes = encodeDataset(ds);
    const back = decodeDataset(bytes);
    expect(back.featureLength).toBe(63);
    expect(back.classes).toEqual(ds.classes);
    expect(back.signers).toEqual(ds.signers);
    expect(back.normalizeCfg).toEqual(ds.normalizeCfg);
    expect(Array.from(back.labels)).toEqual(Array.from(ds.labels));
    expect(Array.from(back.signerIdx)).toEqual(Array.from(ds.signerIdx));
    expect(back.features).toEqual(ds.features);
    expect(Object.is(back.features[5], -0)).toBe(true);
  });

  it('writes the documented header', () => {
    const bytes = encodeDataset(smallDataset());
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(String.fromCharCode(...bytes.subarray(0, 4))).toBe(DATASET_MAGIC);
    expect(view.getUint16(4, true)).toBe(1);
    expect(view.getUint16(6, true)).toBe(63);
    expect(view.getUint32(8, true)).toBe(3);
    expect(view.getUint16(12, true)).toBe(3);
    expect(view.getUint16(14, true)).toBe(2);
    const metaLength = view.getUint32(16, true);
    const meta: unknown = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + metaLength)));
    expect(meta).toMatchObject({ classes: ['A', 'B', 'none'], signers: ['p1', 'p2'] });
    const featOffset = Math.ceil((20 + metaLength) / 4) * 4;
    expect(bytes.length).toBe(featOffset + 3 * 63 * 4 + 3 * 2 + 3 * 2);
  });

  it('round-trips an empty dataset', () => {
    const ds: BinDataset = {
      ...smallDataset(),
      features: new Float32Array(0),
      labels: new Uint16Array(0),
      signerIdx: new Uint16Array(0),
    };
    expect(decodeDataset(encodeDataset(ds)).labels.length).toBe(0);
  });

  it('rejects malformed files', () => {
    const bytes = encodeDataset(smallDataset());
    const badMagic = bytes.slice();
    badMagic[0] = 0x58;
    expect(() => decodeDataset(badMagic)).toThrow(/HNDS/);
    expect(() => decodeDataset(bytes.subarray(0, bytes.length - 1))).toThrow(/length/);
    expect(() => decodeDataset(bytes.subarray(0, 10))).toThrow(/short/);
    expect(() => encodeDataset({ ...smallDataset(), labels: Uint16Array.from([0, 3, 1]) })).toThrow(
      /out of range/,
    );
  });
});

describe('classIndex', () => {
  it('maps letters case-insensitively and skips moving or unknown labels', () => {
    expect(ISL_CLASSES).toHaveLength(24);
    expect(classIndex('A')).toBe(0);
    expect(classIndex('b')).toBe(1);
    expect(classIndex('None')).toBe(23);
    expect(classIndex('J')).toBe(-1);
    expect(classIndex('X')).toBe(-1);
    expect(classIndex('Z')).toBe(-1);
    expect(classIndex('hello')).toBe(-1);
  });
});

describe('parseRecord', () => {
  it('validates the JSONL fields', () => {
    const [r] = syntheticRecords({ signers: ['s'], labels: ['A'], framesPerLabel: 1 });
    if (!r) throw new Error('no record');
    const line = JSON.stringify({
      ...r,
      world: r.world.map((p) => [p.x, p.y, p.z]),
      image: r.image.map((p) => [p.x, p.y, p.z]),
    });
    expect(parseRecord(line)).toEqual(r);
    expect(() => parseRecord('[]')).toThrow();
    expect(() => parseRecord(line.replace('"Right"', '"Up"'))).toThrow(/handedness/);
    expect(() => parseRecord(JSON.stringify({ ...JSON.parse(line), world: [[0, 0, 0]] }))).toThrow(/world/);
  });
});

describe('dedupeConsecutive', () => {
  const v = (x: number) => Float32Array.from({ length: 4 }, () => x);

  it('drops frames close to the last kept frame of the same group only', () => {
    const items = [
      { key: 'a', features: v(0) },
      { key: 'a', features: v(0.001) }, // duplicate of 0
      { key: 'b', features: v(0.001) }, // other group: kept
      { key: 'a', features: v(0.002) }, // still within 0.01 of the last kept (0)
      { key: 'a', features: v(0.02) }, // far enough
      { key: 'a', features: v(0.025) }, // duplicate of 0.02
    ];
    expect(dedupeConsecutive(items, 0.01)).toEqual([0, 2, 4]);
  });

  it('compares against the last kept frame, so slow drift is still sampled', () => {
    const items = Array.from({ length: 10 }, (_, i) => ({ key: 'a', features: v(i * 0.004) }));
    expect(dedupeConsecutive(items, 0.01)).toEqual([0, 3, 6, 9]);
  });

  it('keeps everything with threshold 0', () => {
    const items = [0, 0, 0].map(() => ({ key: 'a', features: v(1) }));
    expect(dedupeConsecutive(items, 0)).toEqual([0, 1, 2]);
  });
});

describe('buildDataset', () => {
  it('normalizes with the app normalize(), maps labels and counts what it skips', () => {
    const records = syntheticRecords({
      signers: ['p1', 'p2'],
      labels: ['A', 'b', 'J', 'none'],
      framesPerLabel: 3,
      noise: 0.002,
    });
    // An exact repeat of the previous frame is a duplicate; a collapsed hand is degenerate.
    const last = records[records.length - 1];
    if (!last) throw new Error('no records');
    records.push({ ...last, file: 'p2/none/dup.jpg' });
    records.push({ ...last, file: 'p2/none/flat.jpg', world: last.world.map(() => ({ x: 0, y: 0, z: 0 })) });

    const { dataset, stats } = buildDataset(records, { dedupeThreshold: 1e-4 });
    expect(stats.records).toBe(2 * 4 * 3 + 2);
    expect(stats.unknownLabel).toBe(6);
    expect(stats.unknownLabels).toEqual({ J: 6 });
    expect(stats.degenerate).toBe(1);
    expect(stats.duplicates).toBe(1);
    expect(stats.kept).toBe(18);
    expect(dataset.signers).toEqual(['p1', 'p2']);
    expect(dataset.classes).toEqual([...ISL_CLASSES]);
    expect(stats.perClass).toEqual({ A: 6, B: 6, none: 6 });
    expect(stats.perSigner).toEqual({ p1: 9, p2: 9 });

    const first = records[0];
    if (!first) throw new Error('no records');
    expect(dataset.features.subarray(0, 63)).toEqual(normalize(first.world, first.handedness));
    expect(dataset.labels[0]).toBe(0);
    expect(dataset.labels[3]).toBe(1);
    expect(dataset.labels[6]).toBe(23);
    expect(dataset.signerIdx[9]).toBe(1);
  });

  it('drops near-identical consecutive frames with a larger threshold', () => {
    const records = syntheticRecords({ signers: ['p1'], labels: ['A'], framesPerLabel: 20, noise: 1e-5 });
    const { stats } = buildDataset(records, { dedupeThreshold: 0.01 });
    expect(stats.kept).toBe(1);
    expect(stats.duplicates).toBe(19);
  });
});
