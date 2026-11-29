/**
 * Versioned JSON model format:
 *
 * ```
 * { format: 1, arch, classes, normalizeCfg, seed, weights }
 * ```
 *
 * `weights` is base64 of the little-endian float32 values in `Sequential.params()` order:
 * for each layer, `W` (inputs x units, row-major) then `b`.
 * `normalizeCfg` is opaque JSON owned by the feature pipeline; the engine only stores it.
 * Base64 is implemented here so it works in Node, browsers and workers without Buffer or DOM APIs.
 */
import { isActivationName } from './activations';
import type { InitName } from './layers';
import { type Arch, type LayerSpec, Sequential } from './model';

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export const MODEL_FORMAT = 1;

export interface ModelJson {
  format: typeof MODEL_FORMAT;
  arch: Arch;
  /** Class label per output unit. */
  classes: string[];
  normalizeCfg: JsonValue;
  seed: number;
  /** base64(little-endian Float32 weights). */
  weights: string;
}

export interface ModelMeta {
  classes: string[];
  normalizeCfg?: JsonValue;
  /** Defaults to the model's seed. */
  seed?: number;
}

export interface LoadedModel {
  model: Sequential;
  classes: string[];
  normalizeCfg: JsonValue;
  seed: number;
}

const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const LOOKUP = (() => {
  const t = new Int16Array(128).fill(-1);
  for (let i = 0; i < ALPHABET.length; i++) t[ALPHABET.charCodeAt(i)] = i;
  return t;
})();

/** Standard base64 (RFC 4648) with `=` padding. */
export function encodeBase64(bytes: Uint8Array): string {
  const parts: string[] = [];
  let chunk = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i] as number;
    const b1 = i + 1 < bytes.length ? (bytes[i + 1] as number) : 0;
    const b2 = i + 2 < bytes.length ? (bytes[i + 2] as number) : 0;
    const n = (b0 << 16) | (b1 << 8) | b2;
    chunk += ALPHABET[(n >> 18) & 63];
    chunk += ALPHABET[(n >> 12) & 63];
    chunk += i + 1 < bytes.length ? ALPHABET[(n >> 6) & 63] : '=';
    chunk += i + 2 < bytes.length ? ALPHABET[n & 63] : '=';
    if (chunk.length >= 4096) {
      parts.push(chunk);
      chunk = '';
    }
  }
  parts.push(chunk);
  return parts.join('');
}

/** Decodes standard base64; throws on invalid characters or length. Whitespace is ignored. */
export function decodeBase64(text: string): Uint8Array {
  const s = text.replace(/\s+/g, '');
  if (s.length % 4 !== 0) throw new Error('decodeBase64: length is not a multiple of 4');
  const pad = s.endsWith('==') ? 2 : s.endsWith('=') ? 1 : 0;
  const out = new Uint8Array((s.length / 4) * 3 - pad);
  let o = 0;
  for (let i = 0; i < s.length; i += 4) {
    let n = 0;
    for (let j = 0; j < 4; j++) {
      const ch = s.charCodeAt(i + j);
      const isPad = ch === 61 && i + j >= s.length - pad; // '='
      const v = isPad ? 0 : ch < 128 ? (LOOKUP[ch] as number) : -1;
      if (v < 0) throw new Error(`decodeBase64: invalid character at ${i + j}`);
      n = (n << 6) | v;
    }
    if (o < out.length) out[o++] = (n >> 16) & 255;
    if (o < out.length) out[o++] = (n >> 8) & 255;
    if (o < out.length) out[o++] = n & 255;
  }
  return out;
}

/** base64 of the values as little-endian float32. */
export function float32ToBase64(values: Float32Array): string {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < values.length; i++) view.setFloat32(i * 4, values[i] as number, true);
  return encodeBase64(bytes);
}

export function base64ToFloat32(text: string): Float32Array {
  const bytes = decodeBase64(text);
  if (bytes.length % 4 !== 0) throw new Error('base64ToFloat32: byte length is not a multiple of 4');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(bytes.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

export function serializeModel(model: Sequential, meta: ModelMeta): ModelJson {
  if (meta.classes.length !== model.numClasses) {
    throw new Error(`serializeModel: ${meta.classes.length} classes for ${model.numClasses} outputs`);
  }
  return {
    format: MODEL_FORMAT,
    arch: { inputs: model.arch.inputs, layers: model.arch.layers.map((l) => ({ ...l })) },
    classes: [...meta.classes],
    normalizeCfg: meta.normalizeCfg ?? null,
    seed: meta.seed ?? model.seed,
    weights: float32ToBase64(model.getWeights()),
  };
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function isPositiveInt(v: unknown): v is number {
  return typeof v === 'number' && Number.isInteger(v) && v > 0;
}

function isJsonValue(v: unknown, depth = 0): v is JsonValue {
  if (depth > 64) return false;
  if (v === null || typeof v === 'boolean' || typeof v === 'string') return true;
  if (typeof v === 'number') return Number.isFinite(v);
  if (Array.isArray(v)) return v.every((x) => isJsonValue(x, depth + 1));
  if (isRecord(v)) return Object.values(v).every((x) => isJsonValue(x, depth + 1));
  return false;
}

function parseLayer(v: unknown, i: number): LayerSpec {
  if (!isRecord(v)) throw new Error(`model json: layer ${i} is not an object`);
  const { units, activation, init, dropout } = v;
  if (!isPositiveInt(units)) throw new Error(`model json: layer ${i} has invalid units`);
  if (!isActivationName(activation)) throw new Error(`model json: layer ${i} has invalid activation`);
  const spec: LayerSpec = { units, activation };
  if (init !== undefined) {
    if (init !== 'he' && init !== 'xavier') throw new Error(`model json: layer ${i} has invalid init`);
    spec.init = init satisfies InitName;
  }
  if (dropout !== undefined) {
    if (typeof dropout !== 'number' || !(dropout >= 0 && dropout < 1)) {
      throw new Error(`model json: layer ${i} has invalid dropout`);
    }
    spec.dropout = dropout;
  }
  return spec;
}

function parseArch(v: unknown): Arch {
  if (!isRecord(v)) throw new Error('model json: arch is not an object');
  if (!isPositiveInt(v.inputs)) throw new Error('model json: arch.inputs is invalid');
  if (!Array.isArray(v.layers) || v.layers.length === 0)
    throw new Error('model json: arch.layers is invalid');
  return { inputs: v.inputs, layers: v.layers.map((l: unknown, i) => parseLayer(l, i)) };
}

/** Validates model JSON (an object or a JSON string) and rebuilds the model. Throws on anything malformed. */
export function deserializeModel(input: unknown): LoadedModel {
  const json: unknown = typeof input === 'string' ? JSON.parse(input) : input;
  if (!isRecord(json)) throw new Error('model json: not an object');
  if (json.format !== MODEL_FORMAT) throw new Error(`model json: unsupported format ${String(json.format)}`);
  const arch = parseArch(json.arch);
  const { classes, seed, weights } = json;
  const normalizeCfg = json.normalizeCfg ?? null;
  if (!Array.isArray(classes) || !classes.every((c): c is string => typeof c === 'string')) {
    throw new Error('model json: classes must be an array of strings');
  }
  if (typeof seed !== 'number' || !Number.isInteger(seed) || seed < 0) {
    throw new Error('model json: seed must be a non-negative integer');
  }
  if (!isJsonValue(normalizeCfg)) throw new Error('model json: normalizeCfg is not plain JSON');
  if (typeof weights !== 'string') throw new Error('model json: weights must be a base64 string');

  const model = new Sequential(arch, seed);
  if (classes.length !== model.numClasses) {
    throw new Error(`model json: ${classes.length} classes for ${model.numClasses} outputs`);
  }
  const values = base64ToFloat32(weights);
  if (values.length !== model.paramCount) {
    throw new Error(`model json: ${values.length} weights, expected ${model.paramCount}`);
  }
  if (!values.every(Number.isFinite)) throw new Error('model json: weights contain non-finite values');
  model.setWeights(values);
  return { model, classes: [...classes], normalizeCfg, seed };
}
