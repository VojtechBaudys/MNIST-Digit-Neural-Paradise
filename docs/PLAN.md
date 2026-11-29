# handnet — implementation plan

> **First prompt for Claude Code:** "Read CLAUDE.md, docs/PLAN.md and docs/DESIGN.md. Do milestone M0 and stop when its acceptance criteria are met."
> Then one prompt per milestone: "Do M1", "Do M2", …

## 1. Product

**What it is:** a trainer for the static letters of the Irish Sign Language fingerspelling alphabet, aimed at people learning ISL.
The app shows a letter. You form it with your hand, and the app tells you whether your handshape is right.
It is a learning aid, **not a translator**.

**Scope v1:** 23 static letters (A–Z minus **J, X, Z**, which involve movement) plus a `none` class (no letter or a relaxed hand).
One hand. Left-handed users are supported by mirroring.

**Why a network written from scratch is enough:** the input is 21 landmarks × 3 coordinates = 63 numbers per frame from
MediaPipe Hand Landmarker. A small MLP (~7k parameters) classifies a single frame. The model is small enough to train
in seconds in the browser, and small enough to visualize completely.

**Screens** (nav order): `Practice` · `Collect` · `Train` · `Explain`

| Screen | Purpose |
|---|---|
| Practice | The product. Shows a target letter and a live prediction; you hold the shape for 600 ms at p ≥ 0.8 to pass. Tracks progress per letter. |
| Collect | Records your own samples per class (hold-to-record). Lets you manage classes and sessions, and export or import. |
| Train | Hyperparameters, start/pause/step/reset, live network graph, training dashboard. |
| Explain | Walks one sample through forward pass → loss → backprop → weight update, with real numbers. |

The app works out of the box with a **pretrained base model** (M7). Collect and Train let a user **fine-tune it on their own hand**.
That is the main lever for accuracy, and the reason in-browser training is a feature rather than a demo.

## 2. Architecture

```
 camera ─► HandLandmarker (MediaPipe, VIDEO mode) ─► 21×(x,y,z) + handedness
                                                     │
                                         features/normalize.ts
                                                     │  Float32Array(63)
             ┌───────────────────────────────────────┼─────────────────────────────┐
             ▼                                       ▼                             ▼
     live inference (main thread,          Collect → IndexedDB samples      Explain (engine/trace)
     weights copy, <0.1 ms)                          │
             │                                       ▼
     Practice / prediction bars            train.worker.ts (engine) ──snapshots@~20Hz──► Train dashboard + NetworkGraph
                                                     │
                                              model JSON → IndexedDB / export
```

### 2.1 Feature extraction (`src/features/`)

- `@mediapipe/tasks-vision` `HandLandmarker`, `runningMode: "VIDEO"`, `numHands: 1`, GPU delegate with CPU fallback,
  model and WASM from `public/mediapipe/`. Pin the package version and record it in `docs/DATA.md` (M7 must use the same model version).
- `detectForVideo` is **synchronous and blocks the main thread**. Start on the main thread with a `requestVideoFrameCallback` loop
  and measure. If detection takes more than ~8 ms per frame on a mid-range laptop, move it to a dedicated worker
  (transfer `ImageBitmap` frames). Record the decision in this file.
- Use **world landmarks** (metric, hand-centred) as the primary input. Keep image landmarks for the overlay.
- `normalize(landmarks, handedness, cfg) → Float32Array(63)`:
  1. Translate so the wrist (0) is the origin.
  2. Scale so |wrist → middle-finger MCP (9)| = 1.
  3. If the hand is left, mirror x (one model for both hands; configurable).
  4. **No rotation normalization by default.** Several ISL letters share a handshape and differ only in orientation,
     so rotation is signal. Keep it as a flag, off.
- Tests: translation and scale invariance, mirroring correctness, and output length 63 with no NaN on degenerate input.

### 2.2 Engine (`src/engine/`, zero dependencies)

| File | Contents |
|---|---|
| `rng.ts` | mulberry32 seeded PRNG, `gaussian()`, `shuffleInPlace()` |
| `tensor.ts` | `Mat {rows, cols, data: Float32Array}`; `matmul(a, b, out, transA?, transB?)`, `addRowVec`, `colSum`, elementwise helpers; all with an optional `out` param |
| `activations.ts` | relu, leakyRelu, tanh, sigmoid: forward + derivative |
| `layers.ts` | `Dense(in, out, activation)` with He/Xavier init; cached `x`, `z`, `a` for backward; optional dropout |
| `losses.ts` | fused `softmaxCrossEntropy` (stable), returns loss and `dL/dz = p − y` |
| `optimizers.ts` | SGD, Momentum, Adam; L2 weight decay; optional step/cosine LR schedule |
| `model.ts` | `Sequential`: `forward(X)`, `backward(dLdz)`, `params()`, `predict(x)` |
| `trainer.ts` | epochs, mini-batches, seeded shuffle, early stopping, callbacks `onBatch` / `onEpoch` |
| `metrics.ts` | accuracy, confusion matrix, per-class precision/recall, weight histogram, per-layer gradient L2 norm |
| `trace.ts` | `traceSample(model, x, yTrue)` → per layer `{x, z, a, dLdz, dLdW, dLdb}` + `applyUpdatePreview(lr)` |
| `serialize.ts` | versioned JSON: `{format:1, arch, classes, normalizeCfg, seed, weights: base64(Float32)}` |

Default architecture: `63 → 64 (relu) → 32 (relu) → 24 (softmax)`, Adam with lr 1e-3, batch 32, L2 1e-4.

**Engine tests (must pass before M1 is done):**
- Finite-difference gradient check for every activation, Dense, and the loss (relative error < 1e-2 in Float32;
  run the check on small shapes).
- Learns XOR. Learns a 3-class 2D spiral to >97 % train accuracy in under 2 s in Node.
- Softmax is stable for logits ±1000.
- Same seed gives identical weights after N steps.
- Serialization round-trip gives identical predictions.
- `traceSample` gradients equal the gradients from `backward` for batch size 1.

### 2.3 Worker protocol (`src/workers/protocol.ts`)

A typed discriminated union over plain `postMessage`, with no Comlink.

- UI → worker: `init{arch, seed}`, `loadModel{json}`, `setData{X: Float32Array, y: Uint16Array, sessionIds}`,
  `configure{optimizer, lr, batch, epochs, l2, valStrategy}`, `start`, `pause`, `step`, `reset`, `exportModel`.
- Worker → UI: `progress{epoch, batch, loss, acc, valLoss, valAcc}`,
  `snapshot{weights[], gradNorms[], histograms[], sampleActivations[]}` (throttled to ≤20 Hz, transferable buffers),
  `epochEnd{confusion, perClass}`, `done`, `model{json}`, `error`.
- Validation split is **by recording session**, never by random frame. Consecutive frames are near-duplicates, so a random
  split inflates accuracy.

### 2.4 Storage (`src/data/`)

IndexedDB stores:
- `samples {id, classId, features: Float32Array(63), sessionId, handedness, createdAt}`
- `sessions`
- `classes`
- `models {id, name, json, createdAt, metrics}`
- `progress {letter, attempts, passes, lastSeen}`
- `settings`

Export/import datasets and models as files (JSON + base64 or a small binary format).

### 2.5 Visualization (`src/viz/`)

Each component is a framework-free canvas renderer plus a thin React wrapper. All of them are DPR-aware and redraw only when new data arrives.

**NetworkGraph**
- Layers as columns. The input layer shows **21 landmark nodes** (each aggregating its x, y and z weights) with a toggle to expand to 63.
- Node fill = activation. Edge width = |w|. Edge colour = sign (ink +, accent −).
- A **top-k edges** slider (default 300) keeps it readable.
- Modes: *weights* · *gradients* (edges by |dL/dW| during training) · *live* (activations from the camera, 30 fps).
- Hover a node to see its value, bias, and top incoming and outgoing weights; the rest of the graph dims.
- Clicking an output node shows that letter's confusion row.
- Budget: ≤4 ms per frame for ~4k edges.

**Training dashboard**
- Loss and accuracy curves, train vs val (own LineChart).
- 24×24 confusion matrix with labels. Clicking a cell lists the misclassified samples, and each one opens in Explain.
- Per-class accuracy bars.
- Weight histogram per layer.
- Gradient-norm-per-layer line chart, which shows vanishing or exploding gradients.
- Samples-per-class bar chart, which shows imbalance.

**HandOverlay**
- Landmarks over the mirrored video.
- A small "what the network sees" panel showing the normalized hand.

**Explain mode**, stepper with Prev/Next:
1. Input: the 63 numbers, mapped onto the hand drawing.
2. Layer by layer: pick a neuron and see `z = Σ wᵢxᵢ + b` with its top contributing terms, then `a = f(z)`.
3. Softmax → probabilities.
4. Loss `−log p(true)`.
5. Backward: `dL/dz = p − y` at the output, propagated back, with edges coloured by gradient.
6. Update: `ΔW = −lr · dL/dW` for the selected neuron, before/after values, then a re-run of the forward pass showing the lower loss.

All numbers come from `engine/trace.ts`.

### 2.6 Practice logic

- Smooth probabilities with an exponential moving average (EMA, α ≈ 0.4).
- A pass is p(target) ≥ 0.8 sustained for 600 ms. After a pass, 400 ms cooldown, then the next letter.
- Letter order: prioritise weak letters by pass rate.
- No hand detected → show the "No hand in view" state and do not count the attempt.
- Reference images for each letter: **placeholder slots for now** (see Open questions). Do not scrape images.

## 3. Milestones

Each milestone ends with typecheck + tests + build green and a short summary. Tick the boxes as they are met.

### M0 — Scaffold & style
**Step 0: commit the project files.** README, LICENSE, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, GitHub templates, Dependabot,
`CLAUDE.md`, `.claude/settings.json`, `.gitignore`, `.gitattributes`, `.editorconfig`, `.nvmrc` and `docs/` were copied into
the working tree but are not committed yet. If the repository already had a README, LICENSE or `.gitignore`
(e.g. created by GitHub), merge the content and ask the human if they conflict.
Branch: `chore/project-setup`, then open a PR. Commits, in order:
- [x] `chore: add editor, git and node configuration` (.gitignore, .gitattributes, .editorconfig, .nvmrc)
- [x] `docs: add readme and license`
- [x] `docs: add architecture plan and design spec` (docs/PLAN.md, docs/DESIGN.md)
- [x] `docs: add data and licensing notes` (docs/DATA.md)
- [x] `docs: add contributing guide, security policy and code of conduct`
- [x] `chore(github): add issue and pull request templates`
- [x] `ci: configure dependabot for npm and github actions`
- [x] `chore: add project instructions for coding agents` (CLAUDE.md, .claude/settings.json)

**Then the scaffold.** Branch: `feat/m0-scaffold`. Suggested commits, in order:
- [x] `build: scaffold vite react typescript app` (strict tsconfig, `typecheck` script)
- [x] `build: add eslint and prettier`
- [x] `test: set up vitest`
- [x] `ci: add workflow for typecheck, lint, test and build`: `.github/workflows/ci.yml`, triggered on push to `main` and on PRs;
  `permissions: contents: read`; `concurrency` that cancels superseded runs; `actions/setup-node` with `node-version-file: .nvmrc`
  and the npm cache; `npm ci` → typecheck → lint → test → build
- [x] `build: fetch and self-host mediapipe assets` (`scripts/fetch-mediapipe.mjs` + `postinstall`)
- [x] `feat(ui): add design tokens and self-hosted fonts`
- [x] `feat(ui): add app shell with navigation and empty screens`
- **Done when:** CI is green on the PR, and the shell matches DESIGN.md at desktop and phone widths.

### M1 — Engine
- [x] All files from 2.2 with tests
- [x] `scripts/bench-engine.ts`: prints the spiral result and timing
- **Done when:** every engine test passes and spiral reaches >97 % in under 2 s.

### M2 — Camera & features
- [x] Camera permission flow (prompt, denied, no camera), mirrored video, HandOverlay
- [x] HandLandmarker self-hosted, performance measured, worker decision recorded
- [x] `normalize.ts` + tests; normalized-hand preview panel
- **Done when:** detection runs at ≥25 fps on a laptop and the normalized vector stays stable while the hand moves around the frame.

### M3 — Collect & storage
- [x] Classes: ISL letter preset (23 + none), plus custom classes allowed
- [x] Hold-to-record at ~10 Hz, skipping near-duplicate frames; sessions; sample counts; delete
- [x] Export/import of datasets
- **Done when:** data survives a reload and export → import round-trips exactly.

### M4 — Training in a worker + dashboard
- [x] Worker + protocol, hyperparameter panel, start/pause/step/reset
- [x] Dashboard (2.5), validation split by session
- [x] Save/load models in IndexedDB
- **Done when:** the UI shows no frame drops while training, and 4 self-recorded classes reach >90 % validation accuracy.

### M5 — Network graph
- [x] Renderer + modes + hover + top-k + output-node click
- **Done when:** a frame renders in ≤4 ms and live mode follows the camera smoothly.

### M6 — Practice
- [x] Practice flow (2.6) with live inference on the main thread
- [x] Per-letter progress in IndexedDB; a results view
- **Done when:** a user can run through all 23 letters with a model they fine-tuned themselves.

### M7 — Pretrained ISL base model *(pipeline ready, blocked on licence)*
**Status: pipeline ready, blocked on licence.** The scripts are built and tested on a tiny synthetic dataset only. ISL-HS has not been downloaded, no dataset is committed and no weights are shipped. The app works without a base model: you record samples and train first.
- [x] `scripts/extract_landmarks.py`: runs MediaPipe Hand Landmarker (**same model version as the web app**) over ISL-HS frames and writes landmarks + label + signer id
- [x] `scripts/build-dataset.ts`: normalizes with the same `normalize.ts`, dedupes near-identical frames, writes a compact binary
- [x] `scripts/pretrain.ts`: trains with the same engine in Node; **leave-one-signer-out** evaluation; writes `public/data/isl-base.json` plus a metrics table in DATA.md
- [x] The app loads the base model by default; fine-tuning starts from it (lower lr, optional frozen first layer)
- **Done when:** the app works with no user training, and the LOSO accuracy is reported honestly. *(Open: needs the licence, a real extraction run and real LOSO numbers; tracked in `docs/MANUAL-CHECKS.md`.)*

### M8 — Explain mode
- [x] Stepper (2.5), entry points from Train (any sample, misclassified cells) and from Practice (a frozen current frame)
- **Done when:** a test confirms the displayed values equal `traceSample` output, and the update step visibly lowers the loss.

### M9 — Polish & deploy
- [x] Empty, error and low-light states; responsive pass; accessibility pass (keyboard, focus, text alternatives for canvases)
- [x] `prefers-reduced-motion`
- [ ] Deploy as a static site over HTTPS (Cloudflare Pages or Firebase Hosting); check Chrome, Firefox, Safari, Android Chrome and iOS Safari *(deploy workflow for GitHub Pages is ready but not run; publishing and the cross-browser check are in `docs/MANUAL-CHECKS.md`)*
- **Done when:** the deployed URL passes the cross-browser check and the Lighthouse accessibility score is ≥95.

Order: M0 → M1 → M2 → M3 → M4 → M5 → M6 → M8 → M9. M7 can start any time after M2, once the licence is cleared.

## 4. Risks & decisions

- **Version drift between MediaPipe in Python and on the web** changes the landmark distribution. Pin and document both.
- **ISL-HS has 6 signers and a black background**, so the base model may generalize poorly. Fine-tuning on the user's own hand is the mitigation. Report LOSO accuracy honestly.
- **Orientation matters**, so there is no rotation normalization (2.1).
- **Inflated validation accuracy** from duplicate frames is avoided by splitting on session or signer.
- **Step 0:** the GitHub-created README only had a title, so it was replaced by the project README (no conflict). `.claude/worktrees/` was added to `.gitignore` so local agent worktrees are never committed.
- **M0 versions:** React 18.3 (as CLAUDE.md says, not 19), TypeScript 6.0 (typescript-eslint does not support 7.x yet), Vite 8, Vitest 5, ESLint 10.
- **M0 routing:** hash routes (`#/train`) instead of a router library, so the app stays a plain static site. Shared layout components live in `src/ui/` (not in the CLAUDE.md layout list).
- **M0 fonts:** Archivo (variable, latin subset) and IBM Plex Mono 400/500 woff2 files are committed in `public/fonts/` with their OFL licence files. They are small, OFL allows redistribution, and committing them avoids a runtime or install-time CDN.
- **Unverifiable in this environment:** checks that need a real webcam, real hardware, human visual review or other browsers are listed in `docs/MANUAL-CHECKS.md`.
- **M1 output layer:** the last layer is `linear` and emits logits; softmax is fused into the loss and into `predict*`. The loss is the batch mean of −log p(true), so `dL/dz = (p − y) / batch` (exactly `p − y` for one sample).
- **M1 L2:** coupled L2 (`g + l2·w`) on weights only, not biases. For Adam this is Adam + L2, not AdamW.
- **M1 frozen layers** still compute gradients (shown in gradient norms and Explain), but optimizers skip them.
- **M1 result:** the spiral reaches 99.3 % train accuracy in ~0.25 s in Node (`npm run bench`).
- **M2 detection thread:** detection stays on the main thread (`requestVideoFrameCallback` loop). Measured with Chromium's fake camera and no hand in view (worst case, palm detection every frame) on an Apple M5: GPU delegate 11.9 ms mean headed, 74 ms on headless software WebGL; CPU delegate ~17–18 ms. That is above the 8 ms threshold, but with a tracked hand MediaPipe skips palm detection. A real-webcam measurement on a mid-range laptop is in `docs/MANUAL-CHECKS.md`; if it stays above 8 ms, move detection to a worker.
- **M2 normalization:** the 63 features are `[x0,y0,z0,x1,…]` from world landmarks. MediaPipe gets the un-mirrored frame (only the display is mirrored), so its handedness names the user's own hand. The optional rotation flag aligns wrist → middle MCP with −y (up on screen).
- **M2 live data** goes through a tiny plain-TS store (`src/features/store.ts`) that canvases subscribe to directly, so React does not re-render at camera rate.
- **M3 storage tests:** IndexedDB code is not unit-tested in Node (no fake-indexeddb, to stay within the dependency list). Persistence across a reload and the bit-exact export → import round trip are covered by a Playwright test against the real browser.
- **M3 recording:** a recorder keeps at most one frame per 100 ms and skips frames whose RMS distance to the last kept frame is below 0.01. One hold of the button is one session.
- **M3 dataset file:** JSON with metadata per sample and all features packed into one base64 Float32 block (`format: "handnet-dataset", version: 1`). Import can add to or replace the stored samples.
- **M4 classes:** a new model is trained on every class that has samples (in class-list order), so the output size follows the data. Training from a saved model keeps that model's classes and ignores samples of other classes.
- **M4 worker:** training runs in ~12 ms slices with `setTimeout(0)` between them so pause/step messages are handled promptly; progress and snapshots are throttled to 20 Hz and sent as transferable copies. Epoch-end messages carry the evaluated row indices, true and predicted classes, so confusion cells link to samples.
- **M4 dashboard:** loss and accuracy curves are per epoch (train is the running mean over the epoch's batches, val is a full pass). Without at least two sessions for a class there is no validation set for it; the screen says so.
- **M4 result:** the Playwright test trains a synthetic 4-class dataset (4 sessions per class) to 100 % validation accuracy; the main thread kept a 16.7 ms p95 frame gap over 300 epochs (headless Chromium). Real recorded hands are in `docs/MANUAL-CHECKS.md`.
- **M5 input aggregation:** a landmark node's edge magnitude is the L2 norm of its x, y, z weights (no sign cancellation); the sign comes from the largest component. Live mode colours edges by the contribution a·w of the current sample.
- **M5 top-k:** the edge budget is split across layers in proportion to their edge counts, so every layer stays visible; edges are drawn in at most 36 batched strokes (sign × width bucket × hover state).
- **M5 placement:** the graph lives on the Train screen (section 04). Live mode starts a small camera view there and runs inference on a main-thread copy of the current weights.
- **M5 result:** frame time 1.6–3.2 ms for the default 300 edges in headless Chromium (Playwright). Real-hardware timing and live-mode smoothness are in `docs/MANUAL-CHECKS.md`.
- **M6 letters:** Practice uses the active saved model and offers the ISL letters among its classes, so a model trained on a few letters already works. An attempt starts on the first frame with a hand in view for a letter; Skip moves on without a pass.
- **M6 letter order:** the next letter is drawn with weight 1 − (passes + 1) / (attempts + 2) (+0.05), never repeating the current letter.
- **M6 reference images:** placeholder slots only (open question 2).
- **M7 scope (decided by the human):** the ISL-HS licence is not confirmed, so the pipeline is tested on synthetic data only; nothing is downloaded, no dataset is committed and no weights are shipped. The checkboxes above mean "implemented and tested on synthetic data"; the done-when criterion is still open.
- **M7 app behaviour:** the app fetches `public/data/isl-base.json` at start; a missing or invalid file (the current state) is ignored. If a base model is shipped later it becomes the default model, appears as "ISL base model" in Train, and fine-tuning from it uses lr 3e-4 with the first layer frozen.
- **M7 formats:** landmarks are extracted to JSONL, then packed into an `HNDS` v1 binary (header + JSON metadata + Float32 features + Uint16 labels + Uint16 signer index), see `docs/DATA.md`. The Python MediaPipe pin (`mediapipe==0.10.21`) is a suggestion that must be matched to the web model version before a real run.
- **M8 numbers:** every value on the Explain screen comes from one `traceSample` call and its `applyUpdatePreview(lr)`; the only UI arithmetic is the shown wᵢ·xᵢ terms and a "+ N more" remainder chosen so that the terms, remainder and bias add up to the engine's z exactly. A unit test checks the displayed values are the traced floats (`toBe`) and that the update lowers the loss.
- **M8 model:** Explain uses the active saved model. Step 6 is a plain SGD step (lr editable, default 0.05) on a copy of the model; the saved model is not changed.
- **M8 entry points:** `#/explain?sample=<id>` (from confusion-cell lists in Train, or the sample picker on Explain) and "Explain this frame" on Practice, which hands the live vector and target letter over through a small store.
- **M9 deploy target:** GitHub Pages instead of Cloudflare Pages or Firebase Hosting. Those need an account and CLI that this environment does not have, and GitHub Pages also serves over HTTPS from the same repository. `.github/workflows/deploy.yml` builds with `HANDNET_BASE=/<repo>/` and deploys, but only on manual dispatch: publishing the public site is left to the human (enable Pages with "GitHub Actions" as the source, then run the workflow). The app still builds for any static host with the default base `/`.
- **M9 accessibility:** Lighthouse accessibility scores 100 on all four screens (production build, empty data, Lighthouse 12.8, run ad hoc via `npx`, not a project dependency). A per-screen error boundary, a low-light hint (mean luma < 50 at 32×24), a favicon and a phone-width overflow test were added; the visually hidden chart tables were clipped so they no longer widen the page.
- **Framing:** this is a learning aid, not a translator. Get feedback from ISL users (e.g. via the Irish Deaf Society) before any public launch.

## 5. Open questions (for the human, not Claude Code)

1. **ISL-HS licence** (github.com/marlondcu/ISL): may it be used to train a model that ships in an app? If unclear, contact the authors (DCU School of Computing).
2. **Letter reference images:** draw our own illustrations, or license them from an ISL resource.
3. **Name and domain** for the product.
4. **Later (v2):** J, X and Z need a sequence model over landmark windows (e.g. a 1D conv or GRU written from scratch). Also word-level practice.
