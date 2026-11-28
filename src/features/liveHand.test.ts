import { describe, expect, it } from 'vitest';
import type { HandFrame } from './landmarks';
import { INITIAL_LIVE_HAND, LiveHandTracker, type LiveHandState } from './liveHand';
import { normalize } from './normalize';
import { createStore } from './store';

function hand(): HandFrame {
  const pts = Array.from({ length: 21 }, (_, i) => ({ x: i * 0.01, y: -i * 0.02, z: i * 0.001 }));
  return { image: pts, world: pts, handedness: 'Left', score: 0.9 };
}

describe('LiveHandTracker', () => {
  it('publishes the frame, its normalized vector and rolling timings', () => {
    const store = createStore<LiveHandState>(INITIAL_LIVE_HAND);
    const tracker = new LiveHandTracker(store, undefined, 0);
    tracker.start('CPU');
    expect(store.get()).toMatchObject({ frames: 0, delegate: 'CPU', frame: null });

    const frame = hand();
    tracker.update({ frame, ms: 4 }, 0);
    tracker.update({ frame, ms: 6 }, 40);
    tracker.update({ frame: null, ms: 8 }, 80);

    const s = store.get();
    expect(s.frames).toBe(3);
    expect(s.detectMs).toBeCloseTo(6, 6);
    expect(s.fps).toBeCloseTo(25, 6);
    expect(s.frame).toBeNull();
    expect(s.vector).toBeNull();

    tracker.update({ frame, ms: 6 }, 120);
    expect(store.get().vector).toEqual(normalize(frame.world, 'Left'));
  });

  it('leaves warm-up frames out of the detect-time average', () => {
    const store = createStore<LiveHandState>(INITIAL_LIVE_HAND);
    const tracker = new LiveHandTracker(store, undefined, 2);
    tracker.start('GPU');
    tracker.update({ frame: null, ms: 1500 }, 0);
    tracker.update({ frame: null, ms: 300 }, 40);
    expect(store.get().detectMs).toBe(0);
    tracker.update({ frame: null, ms: 10 }, 80);
    tracker.update({ frame: null, ms: 12 }, 120);
    expect(store.get().detectMs).toBeCloseTo(11, 6);
    expect(store.get().frames).toBe(4);
  });

  it('resets to the initial state', () => {
    const store = createStore<LiveHandState>(INITIAL_LIVE_HAND);
    const tracker = new LiveHandTracker(store);
    tracker.start('GPU');
    tracker.update({ frame: hand(), ms: 3 }, 0);
    tracker.reset();
    expect(store.get()).toEqual(INITIAL_LIVE_HAND);
  });
});
