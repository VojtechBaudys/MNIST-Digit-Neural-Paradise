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

## Evaluation

Accuracy is reported **leave-one-signer-out**. Results go here once M7 is done.
