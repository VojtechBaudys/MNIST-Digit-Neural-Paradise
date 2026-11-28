# handnet

Practise the Irish Sign Language (ISL) fingerspelling alphabet in your browser.
Your webcam sees your hand. A small neural network, written from scratch in TypeScript, checks the handshape.
Every part of that network is visible while it works.

> **Status:** early development. Nothing is usable yet. See the [roadmap](docs/PLAN.md#3-milestones).

## What it does

- **Practice:** the app shows a letter, you form it, and it tells you when the handshape is right.
- **Collect & train:** record your own samples and fine-tune the model on your hand, right in the browser.
- **See inside:** a live graph of the network, training curves, a confusion matrix, and a step-by-step view of one forward
  and backward pass with the real numbers.

v1 covers the 23 static letters. J, X and Z involve movement and are planned for later.

This is a learning aid for people learning ISL. It is not a sign language translator.

## Privacy

Everything runs on your device. The camera stream, your samples and your models never leave the browser.
There is no backend and no analytics.

## How it works

```
webcam → MediaPipe Hand Landmarker → 21 hand points → normalise → 63 numbers → MLP (ours) → letter
```

- Hand landmarks come from [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
- The classifier, its training loop, optimizers and metrics are implemented in `src/engine/` with no ML libraries.
- Training runs in a Web Worker. Visualizations are custom Canvas 2D renderers.

Stack: TypeScript, React, Vite, Vitest.

## Development

Requires Node 24 (see `.nvmrc`).

```bash
npm install
npm run dev        # http://localhost:5173
npm test
npm run build
```

More detail: [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

- [Plan & architecture](docs/PLAN.md)
- [Design spec](docs/DESIGN.md)
- [Data & licences](docs/DATA.md)

## Licence

Code: [MIT](LICENSE). Datasets and third-party models keep their own licences; see [docs/DATA.md](docs/DATA.md).
