/**
 * Engine benchmark (Node): trains the 3-class spiral and the default 63 → 64 → 32 → 24 model on
 * random data, then prints accuracy and timing. Run with `npm run bench`.
 */
import { performance } from 'node:perf_hooks';
import {
  type Arch,
  Rng,
  Sequential,
  TrainSession,
  createDefaultModel,
  defaultTrainConfig,
  evaluate,
  makeSpiral,
  traceSample,
  zeros,
} from '../src/engine/index';

const SPIRAL_TARGET_ACC = 0.97;
const SPIRAL_BUDGET_MS = 2000;

function spiral(): boolean {
  const data = makeSpiral(100, 3, 1);
  const arch: Arch = {
    inputs: 2,
    layers: [
      { units: 64, activation: 'relu' },
      { units: 64, activation: 'relu' },
      { units: 3, activation: 'linear' },
    ],
  };
  const model = new Sequential(arch, 1);
  const session = new TrainSession(model, data, {
    epochs: 100,
    batchSize: 32,
    optimizer: { type: 'adam', lr: 0.01 },
  });
  const t0 = performance.now();
  const result = session.run();
  const ms = performance.now() - t0;
  const { acc, loss } = evaluate(model, data);
  const ok = acc > SPIRAL_TARGET_ACC && ms < SPIRAL_BUDGET_MS;
  console.log('spiral (300 points, 3 classes, 2-64-64-3 relu, adam lr 0.01, batch 32)');
  console.log(`  epochs ${result.history.length}, steps ${result.steps}`);
  console.log(`  train acc ${(acc * 100).toFixed(2)} %, loss ${loss.toFixed(4)}`);
  console.log(`  time ${ms.toFixed(0)} ms (${((ms / result.steps) * 1000).toFixed(1)} µs/step)`);
  console.log(`  target >${SPIRAL_TARGET_ACC * 100} % in <${SPIRAL_BUDGET_MS} ms: ${ok ? 'PASS' : 'FAIL'}`);
  return ok;
}

function defaultModel(): void {
  const rng = new Rng(2);
  const n = 2400;
  const X = zeros(n, 63);
  for (let i = 0; i < X.data.length; i++) X.data[i] = rng.gaussian();
  const y = Int32Array.from({ length: n }, () => rng.nextInt(24));
  const model = createDefaultModel(1);
  const session = new TrainSession(model, { X, y }, defaultTrainConfig(5));
  const t0 = performance.now();
  const result = session.run();
  const ms = performance.now() - t0;
  console.log(`default model (63-64-32-24, ${model.paramCount} params, batch 32, adam), ${n} random samples`);
  console.log(
    `  ${result.history.length} epochs, ${result.steps} steps in ${ms.toFixed(0)} ms ` +
      `(${((ms / result.steps) * 1000).toFixed(1)} µs/step)`,
  );

  const x = X.data.subarray(0, 63);
  const reps = 10000;
  const out = new Float32Array(24);
  let t = performance.now();
  for (let i = 0; i < reps; i++) model.predict(x, out);
  console.log(`  predict (1 sample): ${(((performance.now() - t) / reps) * 1000).toFixed(1)} µs`);
  t = performance.now();
  for (let i = 0; i < 100; i++) traceSample(model, x, 0);
  console.log(`  traceSample: ${(((performance.now() - t) / 100) * 1000).toFixed(1)} µs`);
}

const ok = spiral();
defaultModel();
process.exitCode = ok ? 0 : 1;
