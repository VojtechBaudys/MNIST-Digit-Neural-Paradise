export const ROUTES = ['practice', 'live', 'collect', 'train', 'explain'] as const;
export type Route = (typeof ROUTES)[number];

export const ROUTE_LABELS: Record<Route, string> = {
  practice: 'Practice',
  live: 'Live',
  collect: 'Collect',
  train: 'Train',
  explain: 'Explain',
};

/** Parses `#/train` style hashes. Unknown hashes fall back to Practice. */
export function parseRoute(hash: string): Route {
  const name = hash.replace(/^#\/?/, '').split(/[/?]/)[0] ?? '';
  return (ROUTES as readonly string[]).includes(name) ? (name as Route) : 'practice';
}

/** Reads one query parameter from a `#/explain?sample=abc` style hash, or null. */
export function hashParam(hash: string, name: string): string | null {
  const q = hash.indexOf('?');
  if (q < 0) return null;
  const value = new URLSearchParams(hash.slice(q + 1)).get(name);
  return value === null || value === '' ? null : value;
}
