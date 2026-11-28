# Data & licences

No raw datasets are committed to this repository. Raw and intermediate files live in `data/raw/` and `data/interim/`,
which are gitignored. Only derived artefacts that we are allowed to redistribute (e.g. trained weights) go into `public/data/`.

## Third-party models

| Asset | Source | Version | Licence | Status |
|---|---|---|---|---|
| Hand Landmarker model (`hand_landmarker.task`) | Google MediaPipe | _pin in M2_ | Apache-2.0 (check model card) | fetched at build time, not committed |
| `@mediapipe/tasks-vision` WASM | npm | _pin in M2_ | Apache-2.0 | copied from `node_modules`, not committed |

The landmark extraction in `scripts/` (M7) **must use the same model version** as the web app.

## Datasets

| Dataset | Content | Licence | May we ship a model trained on it? | Status |
|---|---|---|---|---|
| ISL-HS (github.com/marlondcu/ISL) | ISL handshape frames, 6 signers | **unknown — to verify** | **unknown** | blocked, needs the authors' answer |
| User recordings | collected in-app, stored only in the user's browser | user's own | n/a | — |

## Evaluation

Accuracy is reported **leave-one-signer-out**. Results go here once M7 is done.
