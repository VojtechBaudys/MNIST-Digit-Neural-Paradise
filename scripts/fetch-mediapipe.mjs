// Copies the MediaPipe Tasks Vision WASM runtime out of node_modules and downloads the
// Hand Landmarker model into public/mediapipe/. Runs on postinstall. Nothing here is committed.
//
// The model URL and SHA-256 are pinned. scripts/extract_landmarks.py must use the same file.
// Set HANDNET_SKIP_MODEL_DOWNLOAD=1 to skip the download (e.g. offline installs).

import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
export const MODEL_SHA256 = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'public', 'mediapipe');
const wasmSrc = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const modelPath = join(outDir, 'hand_landmarker.task');

const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');

async function copyWasm() {
  if (!existsSync(wasmSrc)) {
    console.warn('[fetch-mediapipe] @mediapipe/tasks-vision is not installed; skipping WASM copy.');
    return;
  }
  const dest = join(outDir, 'wasm');
  await mkdir(dest, { recursive: true });
  for (const name of await readdir(wasmSrc)) {
    await copyFile(join(wasmSrc, name), join(dest, name));
  }
  console.log(`[fetch-mediapipe] copied WASM runtime to ${dest}`);
}

async function fetchModel() {
  if (existsSync(modelPath) && sha256(await readFile(modelPath)) === MODEL_SHA256) {
    console.log('[fetch-mediapipe] model already present and verified.');
    return;
  }
  if (process.env.HANDNET_SKIP_MODEL_DOWNLOAD === '1') {
    console.warn('[fetch-mediapipe] HANDNET_SKIP_MODEL_DOWNLOAD=1: model not downloaded.');
    return;
  }
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`model download failed: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const digest = sha256(buf);
  if (digest !== MODEL_SHA256) {
    throw new Error(`model checksum mismatch: expected ${MODEL_SHA256}, got ${digest}`);
  }
  await writeFile(modelPath, buf);
  console.log(`[fetch-mediapipe] downloaded and verified ${modelPath}`);
}

await mkdir(outDir, { recursive: true });
await copyWasm();
await fetchModel();
