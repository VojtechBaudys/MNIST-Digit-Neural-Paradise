import { describe, expect, it } from 'vitest';
import { Rng, createDefaultModel, traceSample, type LayerTrace } from '../../engine';
import { buildExplainView, defaultNeuron, neuronView, topByMagnitude, TERMS_SHOWN } from './view';

const CLASSES = ['A', 'B', 'C', 'D', 'E'];

function setup() {
  const model = createDefaultModel(11, CLASSES.length, 63);
  const rng = new Rng(5);
  const x = Float32Array.from({ length: 63 }, () => rng.gaussian());
  const yTrue = 3;
  const trace = traceSample(model, x, yTrue);
  return { model, x, yTrue, trace };
}

const layerAt = (layers: LayerTrace[], i: number): LayerTrace => {
  const l = layers[i];
  if (!l) throw new Error(`no layer ${i}`);
  return l;
};

describe('topByMagnitude and defaultNeuron', () => {
  it('orders by absolute value, ties to the lower index', () => {
    const v = [0.1, -3, 2, 3, 0];
    expect(topByMagnitude(v.length, (i) => v[i] ?? 0, 3)).toEqual([1, 3, 2]);
  });

  it('picks the most active unit', () => {
    const { trace } = setup();
    const l0 = layerAt(trace.layers, 0);
    const j = defaultNeuron(l0);
    expect(Math.max(...l0.a)).toBe(l0.a[j]);
  });
});

describe('neuronView', () => {
  it('shows the top terms and a remainder that sums exactly to z', () => {
    const { trace } = setup();
    const l0 = layerAt(trace.layers, 0);
    const j = defaultNeuron(l0);
    const v = neuronView(l0, j);
    expect(v.terms).toHaveLength(TERMS_SHOWN);
    expect(v.restCount).toBe(63 - TERMS_SHOWN);
    const mags = v.terms.map((t) => Math.abs(t.product));
    expect([...mags].sort((a, b) => b - a)).toEqual(mags);
    const total = v.terms.reduce((s, t) => s + t.product, 0) + v.restValue + v.bias;
    expect(total).toBeCloseTo(v.z, 12);
    // The remainder is the genuine sum of the hidden terms (up to float32 rounding of z).
    const shown = new Set(v.terms.map((t) => t.index));
    let hidden = 0;
    for (let i = 0; i < 63; i++) if (!shown.has(i)) hidden += (l0.W[i * l0.units + j] ?? 0) * (l0.x[i] ?? 0);
    expect(v.restValue).toBeCloseTo(hidden, 4);
    expect(v.terms[0]?.label).toMatch(/ [xyz]$/);
  });
});

describe('buildExplainView', () => {
  const { trace, x, yTrue } = setup();
  const layer = 1;
  const l = layerAt(trace.layers, layer);
  const neuron = defaultNeuron(l);
  const lr = 0.05;
  const view = buildExplainView(trace, { layer, neuron, lr, classLabels: CLASSES });

  it('shows the input exactly as traced', () => {
    expect(view.input.features).toBe(trace.input);
    expect(Array.from(trace.input)).toEqual(Array.from(x));
    expect(view.input.landmarks).toHaveLength(21);
    view.input.landmarks.forEach((r) => {
      expect(r.x).toBe(trace.input[r.index * 3]);
      expect(r.y).toBe(trace.input[r.index * 3 + 1]);
      expect(r.z).toBe(trace.input[r.index * 3 + 2]);
    });
  });

  it('shows the neuron values exactly as traced', () => {
    const n = view.neuron;
    expect(n.z).toBe(l.z[neuron]);
    expect(n.a).toBe(l.a[neuron]);
    expect(n.bias).toBe(l.b[neuron]);
    expect(n.activation).toBe(l.activation);
    n.terms.forEach((t) => {
      expect(t.w).toBe(l.W[t.index * l.units + neuron]);
      expect(t.x).toBe(l.x[t.index]);
    });
  });

  it('shows probabilities, logits and the loss exactly as traced', () => {
    expect(view.softmax.rows).toHaveLength(CLASSES.length);
    view.softmax.rows.forEach((r) => {
      expect(r.p).toBe(trace.probabilities[r.index]);
      expect(r.logit).toBe(trace.logits[r.index]);
      expect(r.label).toBe(CLASSES[r.index]);
    });
    expect(view.softmax.rows[0]?.index).toBe(trace.predicted);
    expect(view.softmax.predicted).toBe(trace.predicted);
    expect(view.loss.loss).toBe(trace.loss);
    expect(view.loss.trueIndex).toBe(yTrue);
    expect(view.loss.pTrue).toBe(trace.probabilities[yTrue]);
  });

  it('shows the backward pass exactly as traced', () => {
    const out = layerAt(trace.layers, trace.layers.length - 1);
    view.backward.output.forEach((r) => {
      expect(r.dLdz).toBe(out.dLdz[r.index]);
      expect(r.p).toBe(trace.probabilities[r.index]);
      expect(r.y).toBe(r.index === yTrue ? 1 : 0);
    });
    expect(view.backward.layers.map((g) => g.layer)).toEqual([2, 1, 0]);
    view.backward.layers.forEach((g) => {
      const t = layerAt(trace.layers, g.layer);
      g.top.forEach((u) => {
        expect(u.dLdz).toBe(t.dLdz[u.unit]);
        expect(u.dLda).toBe(t.dLda[u.unit]);
      });
      if (g.layer === layer) expect(g.selected?.dLdz).toBe(t.dLdz[neuron]);
      else expect(g.selected).toBeNull();
    });
    const graph = view.backward.graph;
    graph.grads?.forEach((gw, i) => expect(gw).toBe(trace.layers[i]?.dLdW));
    expect(graph.activations?.at(-1)).toBe(trace.probabilities);
    expect(graph.activations?.[1]).toBe(trace.layers[0]?.a);
  });

  it('shows the update exactly as previewed and lowers the loss', () => {
    const preview = trace.applyUpdatePreview(lr);
    const u = view.update;
    expect(u.lr).toBe(lr);
    u.weights.forEach((w) => {
      const k = w.index * l.units + neuron;
      expect(w.before).toBe(l.W[k]);
      expect(w.grad).toBe(l.dLdW[k]);
      expect(w.delta).toBe(preview.layers[layer]?.deltaW[k]);
      expect(w.after).toBe(preview.layers[layer]?.W[k]);
    });
    expect(u.bias.before).toBe(l.b[neuron]);
    expect(u.bias.grad).toBe(l.dLdb[neuron]);
    expect(u.bias.after).toBe(preview.layers[layer]?.b[neuron]);
    expect(u.zAfter).toBe(preview.forward[layer]?.z[neuron]);
    expect(u.lossBefore).toBe(trace.loss);
    expect(u.lossAfter).toBe(preview.loss);
    expect(u.pTrueAfter).toBe(preview.probabilities[yTrue]);
    expect(u.predictedAfter).toBe(preview.predicted);
    expect(u.lossAfter).toBeLessThan(u.lossBefore);
    expect(u.lossChange).toBeLessThan(0);
  });

  it('clamps an out-of-range neuron and rejects a missing layer', () => {
    const v = buildExplainView(trace, { layer: 0, neuron: 999, lr });
    expect(v.neuron.neuron).toBe(trace.layers[0]!.units - 1);
    expect(v.softmax.rows[0]?.label).toMatch(/^class /);
    expect(() => buildExplainView(trace, { layer: 7, neuron: 0, lr })).toThrow();
  });
});
