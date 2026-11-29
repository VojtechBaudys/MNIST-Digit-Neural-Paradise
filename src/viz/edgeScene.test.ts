import { describe, expect, it } from 'vitest';
import { EDGE_BUCKETS, EDGE_DIM, EDGE_HIGHLIGHT, EDGE_NORMAL, EdgeScene, WIDTH_LEVELS } from './edgeScene';
import type { LayerWeights, NetworkData } from './network';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function network(sizes: number[], seed = 3): NetworkData {
  const next = rng(seed);
  const layers: LayerWeights[] = [];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const inN = sizes[l]!;
    const out = sizes[l + 1]!;
    layers.push({
      in: inN,
      out,
      W: Float32Array.from({ length: inN * out }, () => (next() - 0.5) * 0.5),
      b: new Float32Array(out),
    });
  }
  const activations = sizes.map((n) => Float32Array.from({ length: n }, () => next()));
  return { layers, activations };
}

/** Bucket → edge ids, with the state decoded from the bucket index. */
function bucketsByState(scene: EdgeScene) {
  const states = new Map<number, number[]>();
  for (let b = 0; b < EDGE_BUCKETS; b++) {
    const state = Math.floor(b / (2 * WIDTH_LEVELS));
    for (let k = scene.offsets[b]!; k < scene.offsets[b + 1]!; k++) {
      states.set(state, [...(states.get(state) ?? []), scene.order[k]!]);
    }
  }
  return states;
}

describe('EdgeScene', () => {
  const data = network([63, 64, 32, 24]);

  it('selects top-k edges split across layers', () => {
    const scene = new EdgeScene();
    scene.update(data, 'weights', true, 300);
    expect(scene.sizes).toEqual([21, 64, 32, 24]);
    expect(scene.totalEdges).toBe(21 * 64 + 64 * 32 + 32 * 24);
    expect(scene.selectedCount).toBe(300);
    scene.buildBuckets(null);
    const states = bucketsByState(scene);
    const normal = states.get(EDGE_NORMAL) ?? [];
    expect(normal).toHaveLength(300);
    expect(new Set(normal).size).toBe(300);
    const perLayer = [0, 0, 0];
    for (const id of normal) perLayer[scene.layerOf(id)]!++;
    expect(perLayer).toEqual([97, 148, 55]);
  });

  it('keeps the largest edges of each layer', () => {
    const scene = new EdgeScene();
    scene.update(data, 'weights', false, 6848);
    expect(scene.selectedCount).toBe(6848);
    scene.update(data, 'weights', false, 10);
    scene.buildBuckets(null);
    const ids = bucketsByState(scene).get(EDGE_NORMAL) ?? [];
    const layer0 = ids.filter((id) => scene.layerOf(id) === 0).map((id) => Math.abs(scene.valueOf(id)));
    const all0 = Array.from(scene.values[0]!.subarray(0, 63 * 64), Math.abs).sort((a, b) => b - a);
    expect(layer0.sort((a, b) => b - a)).toEqual(all0.slice(0, layer0.length));
  });

  it('highlights every edge of the hovered node and dims the rest', () => {
    const scene = new EdgeScene();
    scene.update(data, 'weights', true, 300);
    scene.buildBuckets({ layer: 2, index: 5 });
    const states = bucketsByState(scene);
    const hi = states.get(EDGE_HIGHLIGHT) ?? [];
    expect(hi).toHaveLength(64 + 24);
    for (const id of hi) {
      const l = scene.layerOf(id);
      const local = id - scene.edgeOffsets[l]!;
      if (l === 1) expect(local % 32).toBe(5);
      else expect(Math.floor(local / 24)).toBe(5);
    }
    const dim = states.get(EDGE_DIM) ?? [];
    expect(dim.every((id) => !hi.includes(id))).toBe(true);
    expect(states.get(EDGE_NORMAL)).toBeUndefined();
  });

  it('puts negative edges in the negative buckets', () => {
    const scene = new EdgeScene();
    scene.update(data, 'gradients', true, 500);
    scene.buildBuckets(null);
    for (let b = 0; b < 2 * WIDTH_LEVELS; b++) {
      const negative = b >= WIDTH_LEVELS;
      for (let k = scene.offsets[b]!; k < scene.offsets[b + 1]!; k++) {
        expect(scene.valueOf(scene.order[k]!) < 0).toBe(negative);
      }
    }
  });

  it('lists the strongest selected edges of a layer', () => {
    const scene = new EdgeScene();
    scene.update(data, 'weights', true, 300);
    const ids = scene.strongestInLayer(2, 4);
    expect(ids).toHaveLength(4);
    expect(ids.every((id) => scene.layerOf(id) === 2)).toBe(true);
    const mags = ids.map((id) => Math.abs(scene.valueOf(id)));
    expect(mags).toEqual([...mags].sort((a, b) => b - a));
  });

  it('prepares a live frame of all edges well inside the 4 ms frame budget', () => {
    const scene = new EdgeScene();
    const big = network([63, 64, 32, 24], 9);
    for (let i = 0; i < 20; i++) {
      scene.update(big, 'live', false, 6848);
      scene.buildBuckets({ layer: 1, index: 3 });
    }
    const runs = 100;
    const t0 = performance.now();
    for (let i = 0; i < runs; i++) {
      scene.update(big, 'live', false, 6848);
      scene.buildBuckets({ layer: 1, index: 3 });
    }
    const perFrame = (performance.now() - t0) / runs;
    // Leaves most of the budget for the canvas strokes.
    expect(perFrame).toBeLessThan(2);
  });
});
