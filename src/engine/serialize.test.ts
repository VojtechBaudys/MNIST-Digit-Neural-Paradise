import { describe, expect, it } from 'vitest';
import { Sequential, createDefaultModel } from './model';
import { Rng } from './rng';
import {
  MODEL_FORMAT,
  base64ToFloat32,
  decodeBase64,
  deserializeModel,
  encodeBase64,
  float32ToBase64,
  serializeModel,
} from './serialize';
import { zeros } from './tensor';
import { makeSpiral } from './toy-data';
import { train } from './trainer';

const enc = (s: string): Uint8Array => Uint8Array.from(s, (c) => c.charCodeAt(0));

describe('base64', () => {
  it('matches RFC 4648 test vectors', () => {
    const vectors: [string, string][] = [
      ['', ''],
      ['f', 'Zg=='],
      ['fo', 'Zm8='],
      ['foo', 'Zm9v'],
      ['foob', 'Zm9vYg=='],
      ['fooba', 'Zm9vYmE='],
      ['foobar', 'Zm9vYmFy'],
    ];
    for (const [plain, b64] of vectors) {
      expect(encodeBase64(enc(plain))).toBe(b64);
      expect(Array.from(decodeBase64(b64))).toEqual(Array.from(enc(plain)));
    }
  });

  it('round-trips every byte value and long inputs', () => {
    const bytes = Uint8Array.from({ length: 10000 }, (_, i) => (i * 37) % 256);
    expect(Array.from(decodeBase64(encodeBase64(bytes)))).toEqual(Array.from(bytes));
  });

  it('rejects malformed input and ignores whitespace', () => {
    expect(() => decodeBase64('abc')).toThrow();
    expect(() => decodeBase64('ab!d')).toThrow();
    expect(() => decodeBase64('a=bc')).toThrow();
    expect(Array.from(decodeBase64('Zm9v\nYmFy'))).toEqual(Array.from(enc('foobar')));
  });

  it('round-trips float32 values bit-exactly', () => {
    const values = Float32Array.from([0, -0, 1.5, -3.25e-8, 3.4e38, Math.PI, -1e-45]);
    const back = base64ToFloat32(float32ToBase64(values));
    expect(Array.from(back)).toEqual(Array.from(values));
    expect(Object.is(back[1], -0)).toBe(true);
    expect(() => base64ToFloat32('Zm9v')).toThrow(); // 3 bytes
  });
});

describe('model serialization', () => {
  const classes = Array.from({ length: 24 }, (_, i) => `c${i}`);

  it('writes the versioned format', () => {
    const model = createDefaultModel(11);
    const json = serializeModel(model, { classes, normalizeCfg: { mirrorLeft: true, rotate: false } });
    expect(json.format).toBe(MODEL_FORMAT);
    expect(json.seed).toBe(11);
    expect(json.arch).toEqual(model.arch);
    expect(json.normalizeCfg).toEqual({ mirrorLeft: true, rotate: false });
    expect(typeof json.weights).toBe('string');
    expect(() => serializeModel(model, { classes: ['a'] })).toThrow();
  });

  it('round-trips through JSON text with identical predictions', () => {
    const data = makeSpiral(30, 3, 5);
    const model = new Sequential(
      {
        inputs: 2,
        layers: [
          { units: 16, activation: 'tanh', init: 'xavier' },
          { units: 16, activation: 'leakyRelu', dropout: 0.1 },
          { units: 3, activation: 'linear' },
        ],
      },
      9,
    );
    train(model, data, { epochs: 5, batchSize: 16 });
    const text = JSON.stringify(serializeModel(model, { classes: ['a', 'b', 'c'], seed: 123 }));
    const loaded = deserializeModel(text);
    expect(loaded.classes).toEqual(['a', 'b', 'c']);
    expect(loaded.seed).toBe(123);
    expect(loaded.normalizeCfg).toBeNull();
    expect(loaded.model.arch).toEqual(model.arch);
    expect(Array.from(loaded.model.getWeights())).toEqual(Array.from(model.getWeights()));
    expect(Array.from(loaded.model.predictProba(data.X).data)).toEqual(
      Array.from(model.predictProba(data.X).data),
    );
  });

  it('rejects malformed model json', () => {
    const good = serializeModel(createDefaultModel(1, 3, 4), { classes: ['a', 'b', 'c'] });
    const bad = (patch: Record<string, unknown>): unknown => ({ ...good, ...patch });
    expect(() => deserializeModel(null)).toThrow();
    expect(() => deserializeModel(bad({ format: 2 }))).toThrow(/format/);
    expect(() => deserializeModel(bad({ arch: { inputs: 4, layers: [] } }))).toThrow();
    expect(() => deserializeModel(bad({ arch: { inputs: 0, layers: good.arch.layers } }))).toThrow();
    expect(() =>
      deserializeModel(bad({ arch: { inputs: 4, layers: [{ units: 3, activation: 'softmax' }] } })),
    ).toThrow(/activation/);
    expect(() =>
      deserializeModel(bad({ arch: { inputs: 4, layers: [{ units: 3, activation: 'linear', init: 'x' }] } })),
    ).toThrow(/init/);
    expect(() =>
      deserializeModel(
        bad({ arch: { inputs: 4, layers: [{ units: 3, activation: 'linear', dropout: 2 }] } }),
      ),
    ).toThrow(/dropout/);
    expect(() => deserializeModel(bad({ classes: ['a'] }))).toThrow(/classes/);
    expect(() => deserializeModel(bad({ classes: [1, 2, 3] }))).toThrow(/classes/);
    expect(() => deserializeModel(bad({ seed: -1 }))).toThrow(/seed/);
    expect(() => deserializeModel(bad({ weights: 42 }))).toThrow(/weights/);
    expect(() => deserializeModel(bad({ weights: float32ToBase64(new Float32Array(3)) }))).toThrow(/weights/);
    expect(() =>
      deserializeModel(
        bad({ weights: float32ToBase64(new Float32Array(good.arch.layers.length).fill(NaN)) }),
      ),
    ).toThrow();
    expect(() => deserializeModel(bad({ normalizeCfg: { f: () => 1 } }))).toThrow(/normalizeCfg/);
  });

  it('rejects non-finite weights', () => {
    const model = createDefaultModel(1, 3, 4);
    const w = model.getWeights();
    w[5] = NaN;
    const json = { ...serializeModel(model, { classes: ['a', 'b', 'c'] }), weights: float32ToBase64(w) };
    expect(() => deserializeModel(json)).toThrow(/non-finite/);
  });

  it('predicts identically for random inputs after a round-trip', () => {
    const model = createDefaultModel(21);
    const loaded = deserializeModel(serializeModel(model, { classes })).model;
    const rng = new Rng(3);
    const X = zeros(50, 63);
    for (let i = 0; i < X.data.length; i++) X.data[i] = rng.gaussian();
    expect(Array.from(loaded.predictClasses(X))).toEqual(Array.from(model.predictClasses(X)));
    expect(Array.from(loaded.predictProba(X).data)).toEqual(Array.from(model.predictProba(X).data));
  });
});
