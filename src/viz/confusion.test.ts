import { describe, expect, it } from 'vitest';
import { confusionSummary, hitTest, matrixLayout, moveCell, rowNormalize } from './confusion';

describe('matrixLayout', () => {
  it('fits square cells into the width', () => {
    const l = matrixLayout(514, 24, 34);
    expect(l.cell).toBe(20);
    expect(l.width).toBe(34 + 480);
    expect(l.height).toBe(l.width);
  });

  it('keeps a minimum cell size', () => {
    expect(matrixLayout(10, 24).cell).toBe(4);
  });
});

describe('hitTest', () => {
  const l = matrixLayout(34 + 240, 24, 34); // cell = 10

  it('maps points to cells', () => {
    expect(hitTest(l, 34, 34)).toEqual({ row: 0, col: 0 });
    expect(hitTest(l, 34 + 25, 34 + 99)).toEqual({ row: 9, col: 2 });
    expect(hitTest(l, 34 + 239.9, 34 + 239.9)).toEqual({ row: 23, col: 23 });
  });

  it('returns null outside the grid', () => {
    expect(hitTest(l, 33.9, 50)).toBeNull();
    expect(hitTest(l, 50, 20)).toBeNull();
    expect(hitTest(l, 34 + 240, 50)).toBeNull();
    expect(hitTest(l, 50, 34 + 240)).toBeNull();
    expect(hitTest(matrixLayout(100, 0), 50, 50)).toBeNull();
  });
});

describe('rowNormalize', () => {
  it('divides each row by its sum', () => {
    const out = rowNormalize([3, 1, 0, 0], 2);
    expect(Array.from(out)).toEqual([0.75, 0.25, 0, 0]);
  });
});

describe('confusionSummary', () => {
  it('counts accuracy and the largest confusions', () => {
    const s = confusionSummary([5, 2, 0, 1, 4, 3, 0, 0, 6], 3, 2);
    expect(s.total).toBe(21);
    expect(s.correct).toBe(15);
    expect(s.topConfusions).toEqual([
      { row: 1, col: 2, count: 3 },
      { row: 0, col: 1, count: 2 },
    ]);
  });
});

describe('moveCell', () => {
  it('moves and clamps', () => {
    expect(moveCell(null, 'ArrowDown', 3)).toEqual({ row: 0, col: 0 });
    expect(moveCell({ row: 0, col: 0 }, 'ArrowUp', 3)).toEqual({ row: 0, col: 0 });
    expect(moveCell({ row: 0, col: 0 }, 'ArrowRight', 3)).toEqual({ row: 0, col: 1 });
    expect(moveCell({ row: 2, col: 1 }, 'ArrowDown', 3)).toEqual({ row: 2, col: 1 });
    expect(moveCell({ row: 1, col: 1 }, 'End', 3)).toEqual({ row: 1, col: 2 });
    expect(moveCell(null, 'x', 3)).toBeNull();
  });
});
