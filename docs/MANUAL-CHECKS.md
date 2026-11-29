# Manual checks

Things the automated tests cannot verify (real webcam, real hardware, visual judgement, other browsers).
Tick them when checked. Each item names the milestone it belongs to.

## M0 — Scaffold & style

- [ ] The shell matches DESIGN.md at desktop width (≥1280px): page title, nav underline, 3-column row with 3px rules.
- [ ] The shell matches DESIGN.md at phone width (~375px): columns stack, nav wraps, no horizontal scroll.

## M2 — Camera & features

- [ ] Real webcam: the browser prompt appears only after "Start camera"; blocking the camera shows the denied message; no camera shows the no-camera message; unplugging while live is handled.
- [ ] Detection reaches ≥25 fps on a mid-range laptop with a real hand (see the fps readout on Practice).
- [ ] Detection time with a hand in view stays under ~8 ms on the GPU delegate. If not, move detection to a worker (PLAN 2.1).
- [ ] The normalized vector (the "what the network sees" panel) stays stable while the hand moves around the frame and towards or away from the camera.
- [ ] Handedness: your right hand reads "right"; a left hand is mirrored in the normalized panel. The overlay lines up with the hand in the mirrored video.
- [ ] Safari and Firefox: the camera starts and detection runs (requestAnimationFrame fallback, GPU or CPU delegate).

## M3 — Collect & storage

- [ ] Hold-to-record with a real hand: the counter rises at roughly 10 per second while you move slightly, and stays still when you hold perfectly still (duplicates skipped).
- [ ] Releasing the button (mouse, touch, space bar) saves exactly one session; the class count updates.

## M4 — Training in a worker + dashboard

- [ ] Record 4 classes yourself (at least 2 sessions each) and train: validation accuracy goes above 90 %.
- [ ] While training, the camera view on another tab of the app and the charts stay smooth (no visible frame drops) on a mid-range laptop.
- [ ] The dashboard matches DESIGN.md (curves, confusion matrix, bars, histograms).

## M5 — Network graph

- [ ] With a real GPU, the "frame … ms" readout under the graph stays at or below 4 ms at 300 edges, also while hovering.
- [ ] Live mode follows the camera smoothly with a real hand (node shading and the output column change as you change the handshape).
- [ ] A signal pulse runs along the edges at each epoch end during training, and none runs with `prefers-reduced-motion`.
- [ ] Positive (ink) and negative (accent) edges are distinguishable in greyscale.

## M6 — Practice

- [ ] Record all 23 letters (plus none) yourself, train and save a model, then run through every letter in Practice: each one passes when you hold the right handshape for 0.6 s, and the next letter appears after a short pause.
- [ ] Removing your hand shows "No hand in view." and the attempt count does not rise.
- [ ] Weak letters come up more often after a few rounds.
- [ ] Probability bars update smoothly (no flicker) with a real hand.

## M7 — Pretrained base model (blocked on the ISL-HS licence)

- [ ] Get an answer on the ISL-HS licence (open question 1). Until then, do not download it or ship weights.
- [ ] Check the Python `mediapipe` version in `scripts/requirements-extract.txt` against `@mediapipe/tasks-vision` 1.2.3 and the pinned `hand_landmarker.task` (float16/1).
- [ ] Run `scripts/extract_landmarks.py` on a few real frames and inspect the JSONL (handedness labels, world landmarks).
- [ ] Map the ISL-HS file names to `<signer>/<label>/` or a `--pattern`, run build-dataset and pretrain, and record the leave-one-signer-out table in `docs/DATA.md`.
- [ ] With `public/data/isl-base.json` in place, the app starts with it (Practice works without training) and "ISL base model (fine-tune)" appears in Train.

## M8 — Explain mode

- [ ] Practice → "Explain this frame" with a real hand opens Explain with that frame; the hand drawing looks like your hand.
- [ ] Step through all 6 steps with the keyboard (←/→); a screen reader announces each step title.
- [ ] Step 6 shows a lower loss after the update for a misclassified sample from the confusion matrix.
- [ ] Explain at phone width: tables scroll instead of overflowing the page.
