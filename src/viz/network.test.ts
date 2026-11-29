import { describe, expect, it } from 'vitest';
import {
  aggregateInputActivations,
  aggregateInputWeights,
  columnSizes,
  computeLayout,
  graphSummary,
  hitTestNode,
  layerEdgeValues,
  moveNode,
  nodeInfo,
  nodePosition,
  type LayerWeights,
  type NetworkData,
} from './network';

function layer(inN: number, out: number, f: (i: number, j: number) => number): LayerWeights {
  const W = new Float32Array(inN * out);
  for (let i = 0; i < inN; i++) for (let j = 0; j < out; j++) W[i * out + j] = f(i, j);
  return { in: inN, out, W, b: Float32Array.from({ length: out }, (_, j) => j / 10) };
}

describe('input aggregation', () => {
  it('takes the L2 norm of each landmark and the sign of its dominant axis', () => {
    // 2 landmarks (6 features) -> 2 units.
    // prettier-ignore
    const W = Float32Array.from([
      3, 0, // x0
      4, 1, // y0
      0, -2, // z0
      -1, 0, // x1
      -2, 0, // y1
      2, 0, // z1
    ]);
    const agg = aggregateInputWeights(W, 6, 2);
    expect(agg.length).toBe(4);
    expect(agg[0]).toBeCloseTo(5); // sqrt(9 + 16), dominant +4
    expect(agg[1]).toBeCloseTo(-Math.sqrt(5)); // sqrt(1 + 4), dominant -2
    expect(agg[2]).toBeCloseTo(-3); // sqrt(1 + 4 + 4), first dominant is -2
    expect(agg[3]).toBe(0);
  });

  it('aggregates 63 features to 21 landmarks', () => {
    const W = new Float32Array(63 * 4).fill(1);
    expect(aggregateInputWeights(W, 63, 4).length).toBe(21 * 4);
    const a = Float32Array.from({ length: 63 }, (_, k) => (k % 3 === 0 ? 3 : k % 3 === 1 ? 4 : 0));
    const agg = aggregateInputActivations(a);
    expect(agg.length).toBe(21);
    expect(agg[20]).toBeCloseTo(5);
  });
});

describe('edge values', () => {
  const data: NetworkData = {
    layers: [layer(6, 2, (i, j) => i - j), layer(2, 3, (i, j) => i + j)],
    grads: [new Float32Array(12).fill(0.5), new Float32Array(6).fill(-0.25)],
    activations: [Float32Array.from([1, 0, 0, 2, 0, 0]), Float32Array.from([1, 2]), new Float32Array(3)],
  };

  it('returns weights, gradients or live contributions', () => {
    expect(Array.from(layerEdgeValues(data, 1, 'weights', false))).toEqual([0, 1, 2, 1, 2, 3]);
    expect(Array.from(layerEdgeValues(data, 1, 'gradients', false))).toEqual(new Array(6).fill(-0.25));
    // a = [1, 2]: row 0 scaled by 1, row 1 by 2.
    expect(Array.from(layerEdgeValues(data, 1, 'live', false))).toEqual([0, 1, 2, 2, 4, 6]);
  });

  it('aggregates the input layer when grouped', () => {
    const v = layerEdgeValues(data, 0, 'live', true);
    expect(v.length).toBe(4);
    // Landmark 1, unit 0: contributions (2 * 3, 0 * 4, 0 * 5) -> 6.
    expect(v[2]).toBeCloseTo(6);
  });

  it('falls back to weights without gradients or activations', () => {
    const bare: NetworkData = { layers: data.layers };
    expect(Array.from(layerEdgeValues(bare, 1, 'gradients', false))).toEqual([0, 1, 2, 1, 2, 3]);
    expect(Array.from(layerEdgeValues(bare, 1, 'live', false))).toEqual([0, 1, 2, 1, 2, 3]);
  });

  it('reuses a target buffer', () => {
    const target = new Float32Array(6);
    expect(layerEdgeValues(data, 1, 'weights', false, target)).toBe(target);
  });

  it('lists column sizes', () => {
    expect(columnSizes(data, true)).toEqual([2, 2, 3]);
    expect(columnSizes(data, false)).toEqual([6, 2, 3]);
    expect(columnSizes({ layers: [] }, true)).toEqual([]);
  });
});

describe('layout and hit testing', () => {
  const layout = computeLayout([21, 64, 32, 24], 600, 400);

  it('spaces columns and nodes evenly', () => {
    const xs = layout.columns.map((c) => c.x);
    expect(xs[1]! - xs[0]!).toBeCloseTo(xs[3]! - xs[2]!);
    for (const c of layout.columns) {
      const first = c.y0;
      const last = c.y0 + (c.count - 1) * c.spacing;
      expect(first).toBeGreaterThanOrEqual(0);
      expect(last).toBeLessThanOrEqual(400);
      expect((first + last) / 2).toBeCloseTo(layout.columns[0]!.y0 + (20 * layout.columns[0]!.spacing) / 2);
    }
    expect(layout.node).toBeGreaterThanOrEqual(2);
  });

  it('finds every node at its centre', () => {
    for (let c = 0; c < layout.columns.length; c++) {
      for (let i = 0; i < layout.columns[c]!.count; i++) {
        const [x, y] = nodePosition(layout, c, i);
        expect(hitTestNode(layout, x, y)).toEqual({ layer: c, index: i });
        expect(hitTestNode(layout, x + 1, y - 1)).toEqual({ layer: c, index: i });
      }
    }
  });

  it('misses between columns and outside the nodes', () => {
    const [x0] = nodePosition(layout, 0, 0);
    const [x1] = nodePosition(layout, 1, 0);
    expect(hitTestNode(layout, (x0 + x1) / 2, 200)).toBeNull();
    expect(hitTestNode(layout, x0, -50)).toBeNull();
    expect(hitTestNode(layout, x0, 1000)).toBeNull();
  });

  it('times layout and hit tests', () => {
    const t0 = performance.now();
    for (let i = 0; i < 1000; i++) computeLayout([63, 64, 32, 24], 600 + (i % 7), 400);
    for (let i = 0; i < 10000; i++) hitTestNode(layout, i % 600, i % 400);
    expect(performance.now() - t0).toBeLessThan(200);
  });
});

describe('moveNode', () => {
  const sizes = [21, 64, 32, 24];
  it('moves within and across columns', () => {
    expect(moveNode(null, 'ArrowDown', sizes)).toEqual({ layer: 0, index: 0 });
    expect(moveNode({ layer: 0, index: 0 }, 'ArrowUp', sizes)).toEqual({ layer: 0, index: 0 });
    expect(moveNode({ layer: 0, index: 20 }, 'ArrowRight', sizes)).toEqual({ layer: 1, index: 63 });
    expect(moveNode({ layer: 1, index: 0 }, 'ArrowLeft', sizes)).toEqual({ layer: 0, index: 0 });
    expect(moveNode({ layer: 3, index: 5 }, 'ArrowRight', sizes)).toEqual({ layer: 3, index: 5 });
    expect(moveNode(null, 'Enter', sizes)).toBeNull();
  });
});

describe('nodeInfo', () => {
  const data: NetworkData = {
    layers: [layer(6, 2, (i, j) => (i === 4 ? -9 : i + j)), layer(2, 3, (i, j) => (j === 1 ? -i - 1 : i))],
    activations: [
      new Float32Array(6).fill(1),
      Float32Array.from([0.5, 0.7]),
      Float32Array.from([0.1, 0.8, 0.1]),
    ],
    outputLabels: ['A', 'B', 'C'],
  };
  const values = [layerEdgeValues(data, 0, 'weights', true), layerEdgeValues(data, 1, 'weights', true)];
  const sizes = columnSizes(data, true);

  it('describes a hidden unit with bias and strongest edges', () => {
    const info = nodeInfo(data, values, values, sizes, { layer: 1, index: 0 }, true, 2);
    expect(info.kind).toBe('hidden');
    expect(info.value).toBeCloseTo(0.5);
    expect(info.bias).toBeCloseTo(0);
    expect(info.incoming.map((e) => e.from)).toEqual([1, 0]); // landmark 1 holds the -9
    expect(info.incoming[0]!.weight).toBeLessThan(0);
    expect(info.outgoing.map((e) => e.to)).toEqual([1, 0]);
  });

  it('labels input and output nodes', () => {
    const input = nodeInfo(data, values, values, sizes, { layer: 0, index: 1 }, true);
    expect(input.kind).toBe('input');
    expect(input.label).toBe('landmark 1');
    expect(input.bias).toBeNull();
    expect(input.incoming).toEqual([]);
    expect(input.value).toBeCloseTo(Math.sqrt(3));
    const out = nodeInfo(data, values, values, sizes, { layer: 2, index: 1 }, true);
    expect(out.kind).toBe('output');
    expect(out.label).toBe('B');
    expect(out.outgoing).toEqual([]);
    expect(out.value).toBeCloseTo(0.8);
  });
});

describe('graphSummary', () => {
  it('describes the architecture, strongest edges and top outputs', () => {
    const data: NetworkData = {
      layers: [layer(6, 2, (i) => (i === 3 ? -4 : 0.1)), layer(2, 3, () => 0.2)],
      activations: [new Float32Array(6), new Float32Array(2), Float32Array.from([0.2, 0.7, 0.1])],
      outputLabels: ['A', 'B', 'C'],
    };
    const s = graphSummary(data, 'weights', true, 300, 2);
    expect(s.architecture).toBe('6 → 2 → 3');
    expect(s.totalEdges).toBe(2 * 2 + 2 * 3);
    expect(s.shownEdges).toBe(10);
    expect(s.strongest[0]).toMatch(/^landmark 1 to hidden 1 unit 0: -4/);
    expect(s.strongest).toHaveLength(2);
    expect(s.topOutputs.map((o) => o.label)).toEqual(['B', 'A', 'C']);
  });
});
