# Data & licences

No raw datasets are committed to this repository. Raw and intermediate files live in `data/raw/` and `data/interim/`,
which are gitignored. Only derived artefacts that we are allowed to redistribute (e.g. trained weights) go into `public/data/`.

## Third-party models

| Asset | Source | Version | Licence | Status |
|---|---|---|---|---|
| Hand Landmarker model (`hand_landmarker.task`) | Google MediaPipe, `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` | `float16/1`, SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` | Apache-2.0 (check model card) | fetched at install time, checksum verified, not committed |
| `@mediapipe/tasks-vision` WASM | npm | `1.2.3` (exact pin in `package.json`) | Apache-2.0 | copied from `node_modules`, not committed |

The landmark extraction in `scripts/` (M7) **must use the same model version** as the web app.

## Datasets

| Dataset | Content | Licence | May we ship a model trained on it? | Status |
|---|---|---|---|---|
| ISL-HS (github.com/marlondcu/ISL) | ISL handshape frames, 6 signers | **unknown — to verify** | **unknown** | blocked, needs the authors' answer |
| User recordings | collected in-app, stored only in the user's browser | user's own | n/a | — |

## Pretraining pipeline

The offline pipeline that turns a frame dataset into a base model lives in `scripts/` (M7).
It is **ready but blocked on the ISL-HS licence**: no dataset has been downloaded, no weights are shipped, and nothing
is in `public/data/`. The app works without a base model (users train their own in Collect and Train).
The scripts are tested only on synthetic data generated inside the tests.

### 1. Extract landmarks (Python)

```bash
python3 -m venv scripts/.venv
scripts/.venv/bin/pip install -r scripts/requirements-extract.txt
scripts/.venv/bin/python scripts/extract_landmarks.py data/raw/frames data/interim/landmarks.jsonl
```

Expected layout: `<root>/<signer>/<label>/*.{jpg,jpeg,png}`, e.g. `data/raw/frames/person1/A/0001.jpg`.
ISL-HS is not laid out like this: rearrange it into this layout, or pass `--pattern` with a regex whose named groups
`signer` and `label` match each frame's path relative to the root (check the pattern against the real file names first).

The script runs MediaPipe `HandLandmarker` (IMAGE mode, one hand) with `public/mediapipe/hand_landmarker.task`, the
same file the web app uses, and refuses to run unless its SHA-256 matches the pin above (`--skip-model-check`
overrides this; don't use it for a model you intend to ship). It writes one JSON line per image with a detected hand:
`{file, signer, label, handedness, world: [[x,y,z]×21], image: [[x,y,z]×21]}`. Images without a hand are counted
and skipped. The `mediapipe` pin in `scripts/requirements-extract.txt` is a suggestion: before extracting, check
that it matches the web package and record the version used here.

Tests (standard library only, run in CI): `python3 -m unittest discover -s scripts -p 'test_*.py'`.

### 2. Build the dataset (Node)

```bash
npm run build-dataset -- --in data/interim/landmarks.jsonl --out data/interim/isl.hnds --dedupe 0.01
```

Maps labels onto the ISL preset (A–Z without J, X, Z, plus `none`; single letters are case-insensitive; other labels
are skipped and counted), normalizes the world landmarks with the app's own `normalize()` and
`DEFAULT_NORMALIZE_CONFIG`, drops degenerate hands, and drops a frame when its RMS distance to the previous kept
frame of the same signer and label is below `--dedupe` (default 0.01, the in-app recorder's threshold; 0 keeps all).

Binary format (`HNDS`, version 1, little-endian; code in `scripts/lib/dataset-bin.ts`):

| Offset | Type | Field |
|---|---|---|
| 0 | 4 bytes ASCII | magic `HNDS` |
| 4 | uint16 | format version (1) |
| 6 | uint16 | feature length F (63) |
| 8 | uint32 | sample count N |
| 12 | uint16 | class count C |
| 14 | uint16 | signer count S |
| 16 | uint32 | metadata length M |
| 20 | M bytes UTF-8 | JSON `{classes, signers, normalizeCfg}` |
| … | 0–3 zero bytes | padding to a multiple of 4 |
| | N·F float32 | features, one row per sample |
| | N uint16 | class index per sample |
| | N uint16 | signer index per sample |

### 3. Pretrain and evaluate (Node)

```bash
npm run pretrain -- --data data/interim/isl.hnds --metrics-md data/interim/metrics.md
```

Flags: `--out` (default `public/data/isl-base.json`), `--epochs` (50), `--lr` (1e-3), `--batch` (32), `--l2` (1e-4),
`--seed` (1), `--skip-loso`. The script trains the default architecture (63 → 64 → 32 → 24) with the app's engine.
For **leave-one-signer-out** evaluation it trains a fresh model on all signers but one, measures accuracy on the held-out
signer, repeats this for every signer, and prints a Markdown table with per-signer accuracy and the mean ± sample
standard deviation. It then trains the final model on all signers and writes it in the engine's model JSON format,
with the class list and `normalizeCfg` = `DEFAULT_NORMALIZE_CONFIG`. Don't commit that file until the licence allows it.

## Evaluation

Accuracy is reported **leave-one-signer-out** (see above).

Results: **not run (licence pending).**
