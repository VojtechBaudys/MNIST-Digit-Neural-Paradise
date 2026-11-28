import { useEffect, useRef, useState } from 'react';
import type { Store } from './store';

/** Shallow equality for flat records of primitives. */
export function shallowEqual<T>(a: T, b: T): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  const ra = a as Record<string, unknown>;
  const rb = b as Record<string, unknown>;
  return ka.every((k) => Object.is(ra[k], rb[k]));
}

/**
 * Read a derived value from a fast store at most every `intervalMs`, re-rendering only when it
 * changes. For text readouts and aria summaries of 30 fps data.
 */
export function useStoreSnapshot<T, S>(store: Store<T>, select: (state: T) => S, intervalMs = 250): S {
  const selectRef = useRef(select);
  useEffect(() => {
    selectRef.current = select;
  });
  const [value, setValue] = useState<S>(() => select(store.get()));

  useEffect(() => {
    const read = () => {
      const next = selectRef.current(store.get());
      setValue((prev) => (shallowEqual(prev, next) ? prev : next));
    };
    read();
    const id = setInterval(read, intervalMs);
    return () => clearInterval(id);
  }, [store, intervalMs]);

  return value;
}
