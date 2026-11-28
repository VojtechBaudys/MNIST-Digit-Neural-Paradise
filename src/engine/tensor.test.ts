import { describe, expect, it } from 'vitest';
import {
  add,
  addRowVec,
  argmaxRow,
  clone,
  colSum,
  fromRows,
  get,
  map,
  mat,
  matmul,
  mul,
  row,
  scale,
  set,
  sub,
  zeros,
} from './tensor';

const A = fromRows([
  [1, 2, 3],
  [4, 5, 6],
]); // 2x3
const B = fromRows([
  [7, 8],
  [9, 10],
  [11, 12],
]); // 3x2

describe('mat', () => {
  it('wraps data and checks its length', () => {
    const m = mat(2, 2, new Float32Array([1, 2, 3, 4]));
    expect(get(m, 1, 0)).toBe(3);
    set(m, 1, 0, 9);
    expect(m.data[2]).toBe(9);
    expect(() => mat(2, 2, new Float32Array(3))).toThrow();
    expect(zeros(3, 4).data.length).toBe(12);
  });

  it('rejects ragged rows', () => {
    expect(() => fromRows([[1, 2], [3]])).toThrow();
  });
});

describe('matmul', () => {
  it('multiplies a · b', () => {
    expect(Array.from(matmul(A, B).data)).toEqual([58, 64, 139, 154]);
  });

  it('supports transposed operands', () => {
    const At = fromRows([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
    const Bt = fromRows([
      [7, 9, 11],
      [8, 10, 12],
    ]);
    const expected = [58, 64, 139, 154];
    expect(Array.from(matmul(At, B, undefined, true, false).data)).toEqual(expected);
    expect(Array.from(matmul(A, Bt, undefined, false, true).data)).toEqual(expected);
    expect(Array.from(matmul(At, Bt, undefined, true, true).data)).toEqual(expected);
  });

  it('writes into out and overwrites stale values', () => {
    const out = zeros(2, 2);
    out.data.fill(123);
    const res = matmul(A, B, out);
    expect(res).toBe(out);
    expect(Array.from(out.data)).toEqual([58, 64, 139, 154]);
  });

  it('rejects bad shapes and aliasing', () => {
    expect(() => matmul(A, A)).toThrow();
    expect(() => matmul(A, B, zeros(3, 3))).toThrow();
    const sq = fromRows([
      [1, 2],
      [3, 4],
    ]);
    expect(() => matmul(sq, sq, sq)).toThrow();
  });
});

describe('row-vector and elementwise helpers', () => {
  it('adds a row vector to every row, in place if asked', () => {
    const m = clone(A);
    addRowVec(m, new Float32Array([10, 20, 30]), m);
    expect(Array.from(m.data)).toEqual([11, 22, 33, 14, 25, 36]);
    expect(() => addRowVec(A, new Float32Array(2))).toThrow();
  });

  it('sums columns', () => {
    expect(Array.from(colSum(A))).toEqual([5, 7, 9]);
    const out = new Float32Array([1, 1, 1]);
    colSum(A, out);
    expect(Array.from(out)).toEqual([5, 7, 9]);
  });

  it('adds, subtracts, multiplies and scales', () => {
    expect(Array.from(add(A, A).data)).toEqual([2, 4, 6, 8, 10, 12]);
    expect(Array.from(sub(A, A).data)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(Array.from(mul(A, A).data)).toEqual([1, 4, 9, 16, 25, 36]);
    expect(Array.from(scale(A, 0.5).data)).toEqual([0.5, 1, 1.5, 2, 2.5, 3]);
    expect(Array.from(map(A, (v) => -v).data)).toEqual([-1, -2, -3, -4, -5, -6]);
    expect(() => add(A, B)).toThrow();
  });

  it('finds the argmax of a row and copies rows', () => {
    const m = fromRows([
      [0, 3, 3],
      [5, -1, 2],
    ]);
    expect(argmaxRow(m, 0)).toBe(1);
    expect(argmaxRow(m, 1)).toBe(0);
    expect(Array.from(row(m, 1))).toEqual([5, -1, 2]);
  });
});
