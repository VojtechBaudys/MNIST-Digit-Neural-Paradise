/**
 * Minimal dense matrix helpers on row-major Float32Array storage.
 *
 * Every op takes an optional `out` matrix. Hot loops pass preallocated buffers so training
 * performs no per-step allocations; omitting `out` allocates a fresh result (convenient in tests).
 * `out` must not alias an input unless the op says it is safe.
 */

export interface Mat {
  rows: number;
  cols: number;
  /** Row-major: element (r, c) is `data[r * cols + c]`. */
  data: Float32Array;
}

/** Wraps (or allocates) storage as a `rows x cols` matrix. */
export function mat(rows: number, cols: number, data?: Float32Array): Mat {
  const buf = data ?? new Float32Array(rows * cols);
  if (buf.length !== rows * cols) {
    throw new Error(`mat: data length ${buf.length} does not match ${rows}x${cols}`);
  }
  return { rows, cols, data: buf };
}

export function zeros(rows: number, cols: number): Mat {
  return mat(rows, cols);
}

/** Builds a matrix from nested arrays (tests and small fixtures). */
export function fromRows(rows: readonly (readonly number[])[]): Mat {
  const r = rows.length;
  const c = rows[0]?.length ?? 0;
  const out = zeros(r, c);
  rows.forEach((row, i) => {
    if (row.length !== c) throw new Error('fromRows: ragged rows');
    out.data.set(row, i * c);
  });
  return out;
}

/** Deep copy (or copy into `out`). */
export function clone(a: Mat, out?: Mat): Mat {
  const o = ensureOut(out, a.rows, a.cols, 'clone');
  o.data.set(a.data);
  return o;
}

export function get(a: Mat, r: number, c: number): number {
  return a.data[r * a.cols + c] as number;
}

export function set(a: Mat, r: number, c: number, v: number): void {
  a.data[r * a.cols + c] = v;
}

function ensureOut(out: Mat | undefined, rows: number, cols: number, op: string): Mat {
  if (!out) return zeros(rows, cols);
  if (out.rows !== rows || out.cols !== cols) {
    throw new Error(`${op}: out is ${out.rows}x${out.cols}, expected ${rows}x${cols}`);
  }
  return out;
}

function sameShape(a: Mat, b: Mat, op: string): void {
  if (a.rows !== b.rows || a.cols !== b.cols) {
    throw new Error(`${op}: shape mismatch ${a.rows}x${a.cols} vs ${b.rows}x${b.cols}`);
  }
}

/**
 * `out = op(a) · op(b)` where `op(m)` is `mᵀ` when the matching trans flag is set.
 * `out` must not alias `a` or `b`. Accumulates in float32, like the rest of the engine.
 */
export function matmul(a: Mat, b: Mat, out?: Mat, transA = false, transB = false): Mat {
  const m = transA ? a.cols : a.rows;
  const k = transA ? a.rows : a.cols;
  const kb = transB ? b.cols : b.rows;
  const n = transB ? b.rows : b.cols;
  if (k !== kb) {
    throw new Error(`matmul: inner dims ${k} vs ${kb}`);
  }
  const o = ensureOut(out, m, n, 'matmul');
  if (o.data === a.data || o.data === b.data) throw new Error('matmul: out aliases an input');
  const ad = a.data;
  const bd = b.data;
  const od = o.data;
  // Strides of op(a) and op(b) in terms of the underlying row-major storage.
  const aRow = transA ? 1 : a.cols;
  const aCol = transA ? a.cols : 1;
  const bRow = transB ? 1 : b.cols;
  const bCol = transB ? b.cols : 1;
  od.fill(0);
  if (!transB) {
    // i-k-j order: the inner loop walks contiguous rows of b and out.
    for (let i = 0; i < m; i++) {
      const oBase = i * n;
      for (let p = 0; p < k; p++) {
        const av = ad[i * aRow + p * aCol] as number;
        if (av === 0) continue;
        const bBase = p * bRow;
        for (let j = 0; j < n; j++) {
          od[oBase + j] = (od[oBase + j] as number) + av * (bd[bBase + j] as number);
        }
      }
    }
  } else {
    // a · bᵀ: dot products of rows, contiguous when a is not transposed.
    for (let i = 0; i < m; i++) {
      const oBase = i * n;
      for (let j = 0; j < n; j++) {
        let s = 0;
        const bBase = j * bCol;
        for (let p = 0; p < k; p++) {
          s += (ad[i * aRow + p * aCol] as number) * (bd[bBase + p * bRow] as number);
        }
        od[oBase + j] = s;
      }
    }
  }
  return o;
}

/** `out = a + v` with the row vector `v` broadcast over every row. `out` may alias `a`. */
export function addRowVec(a: Mat, v: Float32Array, out?: Mat): Mat {
  if (v.length !== a.cols) throw new Error(`addRowVec: vector length ${v.length} vs ${a.cols} cols`);
  const o = ensureOut(out, a.rows, a.cols, 'addRowVec');
  const ad = a.data;
  const od = o.data;
  const cols = a.cols;
  for (let r = 0; r < a.rows; r++) {
    const base = r * cols;
    for (let c = 0; c < cols; c++) od[base + c] = (ad[base + c] as number) + (v[c] as number);
  }
  return o;
}

/** Column sums: `out[c] = Σ_r a[r, c]`. */
export function colSum(a: Mat, out?: Float32Array): Float32Array {
  const o = out ?? new Float32Array(a.cols);
  if (o.length !== a.cols) throw new Error(`colSum: out length ${o.length} vs ${a.cols}`);
  o.fill(0);
  const ad = a.data;
  const cols = a.cols;
  for (let r = 0; r < a.rows; r++) {
    const base = r * cols;
    for (let c = 0; c < cols; c++) o[c] = (o[c] as number) + (ad[base + c] as number);
  }
  return o;
}

/** Elementwise `out = a + b`. `out` may alias either input. */
export function add(a: Mat, b: Mat, out?: Mat): Mat {
  sameShape(a, b, 'add');
  const o = ensureOut(out, a.rows, a.cols, 'add');
  for (let i = 0; i < a.data.length; i++) o.data[i] = (a.data[i] as number) + (b.data[i] as number);
  return o;
}

/** Elementwise `out = a - b`. `out` may alias either input. */
export function sub(a: Mat, b: Mat, out?: Mat): Mat {
  sameShape(a, b, 'sub');
  const o = ensureOut(out, a.rows, a.cols, 'sub');
  for (let i = 0; i < a.data.length; i++) o.data[i] = (a.data[i] as number) - (b.data[i] as number);
  return o;
}

/** Elementwise (Hadamard) `out = a ⊙ b`. `out` may alias either input. */
export function mul(a: Mat, b: Mat, out?: Mat): Mat {
  sameShape(a, b, 'mul');
  const o = ensureOut(out, a.rows, a.cols, 'mul');
  for (let i = 0; i < a.data.length; i++) o.data[i] = (a.data[i] as number) * (b.data[i] as number);
  return o;
}

/** `out = s · a`. `out` may alias `a`. */
export function scale(a: Mat, s: number, out?: Mat): Mat {
  const o = ensureOut(out, a.rows, a.cols, 'scale');
  for (let i = 0; i < a.data.length; i++) o.data[i] = (a.data[i] as number) * s;
  return o;
}

/** `out = f(a)` elementwise. `out` may alias `a`. Not for hot loops (closure call per element). */
export function map(a: Mat, f: (v: number) => number, out?: Mat): Mat {
  const o = ensureOut(out, a.rows, a.cols, 'map');
  for (let i = 0; i < a.data.length; i++) o.data[i] = f(a.data[i] as number);
  return o;
}

/** Index of the largest value in row `r` (first one on ties). */
export function argmaxRow(a: Mat, r: number): number {
  const base = r * a.cols;
  let best = 0;
  let bestV = a.data[base] as number;
  for (let c = 1; c < a.cols; c++) {
    const v = a.data[base + c] as number;
    if (v > bestV) {
      bestV = v;
      best = c;
    }
  }
  return best;
}

/** Copies row `r` of `a` into a new (or the given) Float32Array. */
export function row(a: Mat, r: number, out?: Float32Array): Float32Array {
  const o = out ?? new Float32Array(a.cols);
  o.set(a.data.subarray(r * a.cols, (r + 1) * a.cols));
  return o;
}
