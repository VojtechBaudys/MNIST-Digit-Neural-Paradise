import { CanvasRenderer } from './CanvasRenderer';
import { EDGE_DIM, EDGE_HIGHLIGHT, EDGE_NORMAL, EdgeScene, WIDTH_LEVELS, bucketKey } from './edgeScene';
import {
  columnActivations,
  computeLayout,
  GRAPH_MARGIN,
  hitTestNode,
  layerEdgeValues,
  nodeInfo,
  type GraphLayout,
  type GraphMode,
  type NetworkData,
  type NodeInfo,
  type NodeRef,
} from './network';
import { font, prefersReducedMotion, withAlpha } from './theme';

export interface NetworkGraphOptions {
  mode: GraphMode;
  /** Number of edges drawn (default 300). The hovered node's edges are always drawn. */
  topK: number;
  /** Show all 63 input features instead of 21 aggregated landmarks. */
  expandInput: boolean;
  /** Allow the forward-pass signal pulse. Ignored under prefers-reduced-motion. */
  motion: boolean;
}

export const DEFAULT_GRAPH_OPTIONS: NetworkGraphOptions = {
  mode: 'weights',
  topK: 300,
  expandInput: false,
  motion: true,
};

/** Edge alpha per state; negative (accent) edges are a little lighter so sign survives greyscale. */
const EDGE_ALPHA: Record<number, readonly [positive: number, negative: number]> = {
  [EDGE_NORMAL]: [0.8, 0.65],
  [EDGE_DIM]: [0.08, 0.07],
  [EDGE_HIGHLIGHT]: [1, 0.85],
};
const STATE_ORDER = [EDGE_DIM, EDGE_NORMAL, EDGE_HIGHLIGHT] as const;
const ALPHA_STEPS = 10;
const PULSE_MS_PER_LAYER = 220;
const PULSE_EDGES = 24;

export class NetworkGraphRenderer extends CanvasRenderer {
  onHover: ((info: NodeInfo | null) => void) | null = null;
  onOutputClick: ((classIdx: number) => void) | null = null;

  private data: NetworkData = { layers: [] };
  private opts: NetworkGraphOptions = { ...DEFAULT_GRAPH_OPTIONS };
  private readonly scene = new EdgeScene();
  private layout: GraphLayout = computeLayout([], 0, 0);
  private hover: NodeRef | null = null;
  private sceneDirty = true;
  private bucketsDirty = true;
  private edgeStyles: string[] = [];
  private nodeFills: string[] = [];
  private pulseStart = 0;
  private pulseFrame = 0;
  private pulseEdges: number[][] = [];

  /** New weights, gradients or activations. The edge selection is recomputed on the next frame. */
  setData(data: NetworkData): void {
    this.data = data;
    this.sceneDirty = true;
    this.invalidate();
  }

  setOptions(options: Partial<NetworkGraphOptions>): void {
    const prev = this.opts;
    this.opts = { ...prev, ...options };
    if (!this.opts.motion) this.stopPulse();
    if (
      prev.mode !== this.opts.mode ||
      prev.topK !== this.opts.topK ||
      prev.expandInput !== this.opts.expandInput
    ) {
      this.setData(this.data);
    }
  }

  /** Hover or keyboard focus. Emits `onHover` with the node details. */
  setHover(node: NodeRef | null): void {
    if (node?.layer === this.hover?.layer && node?.index === this.hover?.index) return;
    this.hover = node;
    this.bucketsDirty = true;
    this.emitHover();
    this.invalidate();
  }

  get hovered(): NodeRef | null {
    return this.hover;
  }

  get columnSizes(): readonly number[] {
    return this.scene.sizes;
  }

  hitTest(x: number, y: number): NodeRef | null {
    return hitTestNode(this.layout, x, y);
  }

  /** Activates a node: output nodes call `onOutputClick`. */
  activate(node: NodeRef | null): void {
    if (node && node.layer === this.scene.sizes.length - 1) this.onOutputClick?.(node.index);
  }

  /** Plays one signal pulse along the strongest drawn edges, layer by layer. */
  pulse(): void {
    if (!this.opts.motion || prefersReducedMotion() || typeof requestAnimationFrame !== 'function') return;
    this.pulseEdges = this.data.layers.map((_, l) => this.scene.strongestInLayer(l, PULSE_EDGES));
    this.pulseStart = performance.now();
    const tick = () => {
      this.render();
      if (performance.now() - this.pulseStart < PULSE_MS_PER_LAYER * this.data.layers.length) {
        this.pulseFrame = requestAnimationFrame(tick);
      } else {
        this.stopPulse();
      }
    };
    if (this.pulseFrame) cancelAnimationFrame(this.pulseFrame);
    this.pulseFrame = requestAnimationFrame(tick);
  }

  override destroy(): void {
    this.stopPulse();
    super.destroy();
  }

  override refreshTheme(): void {
    this.edgeStyles = [];
    super.refreshTheme();
  }

  protected override onResize(): void {
    this.relayout();
  }

  private stopPulse(): void {
    if (this.pulseFrame && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(this.pulseFrame);
    const wasRunning = this.pulseStart > 0;
    this.pulseFrame = 0;
    this.pulseStart = 0;
    if (wasRunning) this.invalidate();
  }

  private relayout(): void {
    this.layout = computeLayout(this.scene.sizes, this.width, this.height);
  }

  private emitHover(): void {
    if (!this.onHover) return;
    const hover = this.hover;
    if (!hover) {
      this.onHover(null);
      return;
    }
    const grouped = !this.opts.expandInput;
    const values = this.scene.values;
    const weights =
      this.opts.mode === 'weights'
        ? values
        : this.data.layers.map((_, l) => layerEdgeValues(this.data, l, 'weights', grouped));
    this.onHover(nodeInfo(this.data, weights, values, this.scene.sizes, hover, grouped));
  }

  private ensureStyles(): void {
    if (this.edgeStyles.length > 0) return;
    const { ink, accent } = this.theme;
    for (const state of [EDGE_NORMAL, EDGE_DIM, EDGE_HIGHLIGHT]) {
      const [pos, neg] = EDGE_ALPHA[state] ?? [1, 1];
      for (let level = 0; level < WIDTH_LEVELS; level++) {
        this.edgeStyles[bucketKey(state, false, level)] = withAlpha(ink, pos);
        this.edgeStyles[bucketKey(state, true, level)] = withAlpha(accent, neg);
      }
    }
    this.nodeFills = [];
    for (let s = 0; s <= ALPHA_STEPS; s++) this.nodeFills.push(withAlpha(ink, s / ALPHA_STEPS));
  }

  protected draw(ctx: CanvasRenderingContext2D): void {
    const { scene, theme } = this;
    // Selection and bucketing happen here so `lastRenderMs` covers the whole frame.
    if (this.sceneDirty) {
      const before = scene.sizes.join();
      scene.update(this.data, this.opts.mode, !this.opts.expandInput, this.opts.topK);
      const hadHover = this.hover !== null;
      if (scene.sizes.join() !== before) {
        this.relayout();
        this.hover = null;
      }
      this.sceneDirty = false;
      this.bucketsDirty = true;
      if (hadHover) this.emitHover();
    }
    if (scene.sizes.length === 0) return;
    if (this.bucketsDirty) {
      scene.buildBuckets(this.hover);
      this.bucketsDirty = false;
    }
    this.ensureStyles();
    const layout = this.layout;

    // Edges: one stroke per (state, sign, width) bucket.
    const { columns } = layout;
    ctx.lineCap = 'butt';
    for (const state of STATE_ORDER) {
      for (let neg = 0; neg < 2; neg++) {
        for (let level = 0; level < WIDTH_LEVELS; level++) {
          const b = bucketKey(state, neg === 1, level);
          const start = scene.offsets[b] ?? 0;
          const end = scene.offsets[b + 1] ?? 0;
          if (end <= start) continue;
          ctx.strokeStyle = this.edgeStyles[b] ?? theme.ink;
          ctx.lineWidth = 0.5 + level * 0.5;
          ctx.beginPath();
          for (let k = start; k < end; k++) {
            const id = scene.order[k] ?? 0;
            const l = scene.layerOf(id);
            const local = id - (scene.edgeOffsets[l] ?? 0);
            const a = columns[l];
            const z = columns[l + 1];
            if (!a || !z) continue;
            const i = Math.floor(local / z.count);
            const j = local - i * z.count;
            ctx.moveTo(a.x, a.y0 + i * a.spacing);
            ctx.lineTo(z.x, z.y0 + j * z.spacing);
          }
          ctx.stroke();
        }
      }
    }

    // Nodes: square outlines in one path, then activation fills.
    const half = layout.node / 2;
    const grouped = !this.opts.expandInput;
    ctx.beginPath();
    for (const col of columns) {
      for (let i = 0; i < col.count; i++)
        ctx.rect(col.x - half, col.y0 + i * col.spacing - half, layout.node, layout.node);
    }
    ctx.fillStyle = theme.bg;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = theme.dim;
    ctx.stroke();

    const last = columns.length - 1;
    let argmax = -1;
    columns.forEach((col, c) => {
      const act = columnActivations(this.data, c, grouped);
      if (!act) return;
      let max = 0;
      let probabilities = c === last;
      for (let i = 0; i < col.count; i++) {
        const v = act[i] ?? 0;
        if (Math.abs(v) > max) max = Math.abs(v);
        if (v < 0 || v > 1) probabilities = false;
      }
      if (c === last) {
        let best = -Infinity;
        for (let i = 0; i < col.count; i++) {
          if ((act[i] ?? -Infinity) > best) {
            best = act[i] ?? -Infinity;
            argmax = i;
          }
        }
      }
      const scale = probabilities ? 1 : max > 0 ? 1 / max : 0;
      for (let i = 0; i < col.count; i++) {
        const step = Math.round(Math.min(1, Math.abs(act[i] ?? 0) * scale) * ALPHA_STEPS);
        if (step === 0) continue;
        ctx.fillStyle = this.nodeFills[step] ?? theme.ink;
        ctx.fillRect(col.x - half, col.y0 + i * col.spacing - half, layout.node, layout.node);
      }
    });

    if (this.hover) {
      const col = columns[this.hover.layer];
      if (col) {
        ctx.strokeStyle = theme.ink;
        ctx.lineWidth = 2;
        ctx.strokeRect(
          col.x - half - 2,
          col.y0 + this.hover.index * col.spacing - half - 2,
          layout.node + 4,
          layout.node + 4,
        );
      }
    }

    this.drawLabels(ctx, argmax);
    if (this.pulseStart > 0) this.drawPulse(ctx);
  }

  private drawLabels(ctx: CanvasRenderingContext2D, argmax: number): void {
    const { theme, layout, data } = this;
    const { columns } = layout;
    const lastIdx = columns.length - 1;
    const out = columns[lastIdx];
    if (out && out.spacing >= 9) {
      const size = out.spacing >= 13 ? 11 : 9;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < out.count; i++) {
        const strong = i === argmax || i === (this.hover?.layer === lastIdx ? this.hover.index : -1);
        ctx.font = font(theme, size, 'mono', strong ? 700 : 400);
        ctx.fillStyle = strong ? theme.ink : theme.dim;
        ctx.fillText(
          data.outputLabels?.[i] ?? String(i),
          out.x + layout.node / 2 + 6,
          out.y0 + i * out.spacing,
        );
      }
    }
    ctx.font = font(theme, 11);
    ctx.fillStyle = theme.dim;
    ctx.textBaseline = 'bottom';
    columns.forEach((col, c) => {
      const name = c === 0 ? 'input' : c === lastIdx ? 'output' : `hidden ${c}`;
      ctx.textAlign = c === 0 ? 'left' : c === lastIdx ? 'right' : 'center';
      const x = c === 0 ? Math.max(0, col.x - layout.node) : c === lastIdx ? this.width : col.x;
      ctx.fillText(`${name} ${col.count}`, x, this.height - GRAPH_MARGIN.bottom + 20);
    });
  }

  private drawPulse(ctx: CanvasRenderingContext2D): void {
    const { scene, layout, theme } = this;
    const t = (performance.now() - this.pulseStart) / PULSE_MS_PER_LAYER;
    const l = Math.floor(t);
    const f = t - l;
    const ids = this.pulseEdges[l];
    const a = layout.columns[l];
    const z = layout.columns[l + 1];
    if (!ids || !a || !z) return;
    for (const id of ids) {
      const local = id - (scene.edgeOffsets[l] ?? 0);
      const i = Math.floor(local / z.count);
      const j = local - i * z.count;
      const y1 = a.y0 + i * a.spacing;
      const y2 = z.y0 + j * z.spacing;
      ctx.fillStyle = scene.valueOf(id) < 0 ? theme.accent : theme.ink;
      ctx.fillRect(a.x + (z.x - a.x) * f - 1.5, y1 + (y2 - y1) * f - 1.5, 3, 3);
    }
  }
}
