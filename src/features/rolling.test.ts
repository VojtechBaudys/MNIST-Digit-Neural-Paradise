import { describe, expect, it } from 'vitest';
import { FpsMeter, RollingAverage } from './rolling';

describe('RollingAverage', () => {
  it('is 0 when empty', () => {
    expect(new RollingAverage(3).value).toBe(0);
  });

  it('averages the last n samples', () => {
    const avg = new RollingAverage(3);
    avg.push(1);
    expect(avg.value).toBe(1);
    avg.push(2);
    avg.push(3);
    expect(avg.value).toBe(2);
    avg.push(10);
    expect(avg.value).toBe(5);
  });

  it('ignores non-finite samples and resets', () => {
    const avg = new RollingAverage(2);
    avg.push(4);
    avg.push(NaN);
    avg.push(Infinity);
    expect(avg.value).toBe(4);
    avg.reset();
    expect(avg.value).toBe(0);
  });

  it('rejects a bad size', () => {
    expect(() => new RollingAverage(0)).toThrow(RangeError);
  });
});

describe('FpsMeter', () => {
  it('computes frames per second from timestamps', () => {
    const fps = new FpsMeter(10);
    expect(fps.value).toBe(0);
    for (let i = 0; i < 20; i++) fps.tick(i * 40);
    expect(fps.value).toBeCloseTo(25, 6);
  });

  it('ignores repeated timestamps and resets', () => {
    const fps = new FpsMeter(10);
    fps.tick(0);
    fps.tick(0);
    fps.tick(50);
    expect(fps.value).toBeCloseTo(20, 6);
    fps.reset();
    expect(fps.value).toBe(0);
  });
});
