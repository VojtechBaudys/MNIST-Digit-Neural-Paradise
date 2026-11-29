import { describe, expect, it } from 'vitest';
import { type Arch, Sequential } from './model';
import { makeSpiral, makeXor } from './toy-data';
import { type BatchInfo, type EpochInfo, TrainSession, defaultTrainConfig, evaluate, train } from './trainer';
import { Rng } from './rng';
import { zeros } from './tensor';

const spiralArch: Arch = {
  inputs: 2,
  layers: [
    { units: 64, activation: 'relu' },
    { units: 64, activation: 'relu' },
    { units: 3, activation: 'linear' },
  ],
};

function randomDataset(n: number, features: number, classes: number, seed: number) {
  const rng = new Rng(seed);
  const X = zeros(n, features);
  for (let i = 0; i < X.data.length; i++) X.data[i] = rng.gaussian();
  const y = Int32Array.from({ length: n }, () => rng.nextInt(classes));
  return { X, y };
}

describe('TrainSession', () => {
  it('learns XOR', () => {
    const model = new Sequential(
      {
        inputs: 2,
        layers: [
          { units: 8, activation: 'tanh' },
          { units: 2, activation: 'linear' },
        ],
      },
      1,
    );
    const data = makeXor();
    train(model, data, { epochs: 500, batchSize: 4, optimizer: { type: 'adam', lr: 0.05 } });
    expect(Array.from(model.predictClasses(data.X))).toEqual([0, 1, 1, 0]);
    expect(evaluate(model, data).loss).toBeLessThan(0.05);
  });

  it('learns a 3-class spiral to >97% train accuracy in under 2 s', () => {
    const data = makeSpiral(100, 3, 1);
    const model = new Sequential(spiralArch, 1);
    const t0 = performance.now();
    train(model, data, { epochs: 100, batchSize: 32, optimizer: { type: 'adam', lr: 0.01 } });
    const ms = performance.now() - t0;
    expect(evaluate(model, data).acc).toBeGreaterThan(0.97);
    expect(ms).toBeLessThan(2000);
  });

  it('gives identical weights for the same seed, including dropout and shuffling', () => {
    const run = (seed: number): Float32Array => {
      const arch: Arch = {
        inputs: 2,
        layers: [
          { units: 16, activation: 'relu', dropout: 0.2 },
          { units: 3, activation: 'linear' },
        ],
      };
      const model = new Sequential(arch, seed);
      const session = new TrainSession(model, makeSpiral(30, 3, 2), { epochs: 3, batchSize: 8 });
      for (let i = 0; i < 20; i++) session.step();
      return model.getWeights();
    };
    expect(Array.from(run(5))).toEqual(Array.from(run(5)));
    expect(Array.from(run(5))).not.toEqual(Array.from(run(6)));
  });

  it('steps one batch at a time and reports epoch boundaries', () => {
    const data = randomDataset(10, 3, 2, 1);
    const model = new Sequential({ inputs: 3, layers: [{ units: 2, activation: 'linear' }] }, 1);
    const session = new TrainSession(model, data, { epochs: 2, batchSize: 4 });
    expect(session.batchesPerEpoch).toBe(3);
    const sizes: number[] = [];
    const epochs: (EpochInfo | null)[] = [];
    let res = session.step();
    while (res) {
      sizes.push(res.batch.batchSize);
      epochs.push(res.epoch);
      expect(res.done).toBe(session.done);
      res = session.step();
    }
    expect(sizes).toEqual([4, 4, 2, 4, 4, 2]);
    expect(epochs.map((e) => e?.epoch ?? null)).toEqual([null, null, 0, null, null, 1]);
    expect(session.stepCount).toBe(6);
    expect(session.stopReason).toBe('epochs');
    expect(session.step()).toBeNull();
    expect(session.result().history).toHaveLength(2);
  });

  it('calls onBatch and onEpoch, and stops when onEpoch returns false', () => {
    const data = randomDataset(20, 3, 2, 2);
    const val = randomDataset(8, 3, 2, 3);
    const model = new Sequential({ inputs: 3, layers: [{ units: 2, activation: 'linear' }] }, 1);
    const batches: BatchInfo[] = [];
    const epochs: EpochInfo[] = [];
    const result = train(
      model,
      data,
      { epochs: 10, batchSize: 10 },
      {
        val,
        callbacks: {
          onBatch: (b) => batches.push(b),
          onEpoch: (e) => {
            epochs.push(e);
            return e.epoch < 2;
          },
        },
      },
    );
    expect(result.stopReason).toBe('stopped');
    expect(epochs).toHaveLength(3);
    expect(batches).toHaveLength(6);
    expect(batches[5]?.step).toBe(6);
    expect(batches[0]?.lr).toBeCloseTo(1e-3, 9);
    for (const e of epochs) {
      expect(e.valLoss).not.toBeNull();
      expect(e.valAcc).toBeGreaterThanOrEqual(0);
    }
    const ev = evaluate(model, val);
    expect(ev.loss).toBeCloseTo(epochs[2]?.valLoss ?? NaN, 5);
  });

  it('runs epoch by epoch', () => {
    const data = randomDataset(10, 3, 2, 4);
    const model = new Sequential({ inputs: 3, layers: [{ units: 2, activation: 'linear' }] }, 1);
    const session = new TrainSession(model, data, { epochs: 2, batchSize: 3 });
    expect(session.runEpoch()?.epoch).toBe(0);
    expect(session.epoch).toBe(1);
    expect(session.runEpoch()?.epoch).toBe(1);
    expect(session.runEpoch()).toBeNull();
  });

  it('stops early when validation loss stops improving and restores the best weights', () => {
    // Random labels: the model can only overfit, so validation loss soon gets worse.
    const data = randomDataset(40, 4, 3, 5);
    const val = randomDataset(40, 4, 3, 6);
    const model = new Sequential(
      {
        inputs: 4,
        layers: [
          { units: 32, activation: 'relu' },
          { units: 3, activation: 'linear' },
        ],
      },
      1,
    );
    const session = new TrainSession(
      model,
      data,
      { epochs: 500, batchSize: 8, optimizer: { type: 'adam', lr: 0.05 }, earlyStopping: { patience: 3 } },
      { val },
    );
    const result = session.run();
    expect(result.stopReason).toBe('earlyStopping');
    expect(result.history.length).toBeLessThan(500);
    const best = result.history[result.bestEpoch ?? -1];
    expect(best?.best).toBe(true);
    expect(result.history.length).toBe((result.bestEpoch ?? 0) + 1 + 3);
    expect(evaluate(model, val).loss).toBeCloseTo(best?.valLoss ?? NaN, 4);
  });

  it('can monitor training accuracy and stops immediately on stop()', () => {
    const data = randomDataset(10, 3, 2, 7);
    const model = new Sequential({ inputs: 3, layers: [{ units: 2, activation: 'linear' }] }, 1);
    const session = new TrainSession(model, data, {
      epochs: 5,
      batchSize: 5,
      earlyStopping: { patience: 100, monitor: 'acc' },
    });
    session.step();
    session.stop();
    expect(session.done).toBe(true);
    expect(session.stopReason).toBe('stopped');
    expect(session.step()).toBeNull();
  });

  it('validates its inputs', () => {
    const model = new Sequential({ inputs: 3, layers: [{ units: 2, activation: 'linear' }] }, 1);
    const data = randomDataset(4, 3, 2, 8);
    expect(() => new TrainSession(model, { X: zeros(0, 3), y: [] }, { epochs: 1 })).toThrow();
    expect(() => new TrainSession(model, { X: data.X, y: [0] }, { epochs: 1 })).toThrow();
    expect(() => new TrainSession(model, randomDataset(4, 2, 2, 1), { epochs: 1 })).toThrow();
    expect(() => new TrainSession(model, data, { epochs: 0 })).toThrow();
    expect(() => new TrainSession(model, data, { epochs: 1, batchSize: 0 })).toThrow();
    expect(
      () => new TrainSession(model, data, { epochs: 1, earlyStopping: { patience: 1, monitor: 'valLoss' } }),
    ).toThrow();
  });

  it('evaluate handles an empty set', () => {
    const model = new Sequential({ inputs: 3, layers: [{ units: 2, activation: 'linear' }] }, 1);
    expect(Number.isNaN(evaluate(model, { X: zeros(0, 3), y: [] }).acc)).toBe(true);
  });

  it('provides the default hyperparameters', () => {
    expect(defaultTrainConfig(10)).toEqual({
      epochs: 10,
      batchSize: 32,
      optimizer: { type: 'adam', lr: 1e-3, l2: 1e-4 },
    });
  });
});
