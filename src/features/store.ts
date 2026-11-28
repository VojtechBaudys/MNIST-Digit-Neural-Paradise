/**
 * A minimal subscribe/notify store for per-frame data. Canvases subscribe directly and redraw
 * on change, so 30 fps camera data never goes through React state.
 */
export type Listener<T> = (state: T) => void;

export interface Store<T> {
  get(): T;
  /** Replace the state and notify listeners. */
  set(next: T): void;
  /** Returns an unsubscribe function. */
  subscribe(listener: Listener<T>): () => void;
}

export function createStore<T>(initial: T): Store<T> {
  let state = initial;
  const listeners = new Set<Listener<T>>();
  return {
    get: () => state,
    set(next) {
      state = next;
      for (const l of [...listeners]) l(state);
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}
