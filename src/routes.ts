export const ROUTES = ['practice', 'collect', 'train', 'explain'] as const;
export type Route = (typeof ROUTES)[number];

export const ROUTE_LABELS: Record<Route, string> = {
  practice: 'Practice',
  collect: 'Collect',
  train: 'Train',
  explain: 'Explain',
};

/** Parses `#/train` style hashes. Unknown hashes fall back to Practice. */
export function parseRoute(hash: string): Route {
  const name = hash.replace(/^#\/?/, '').split(/[/?]/)[0] ?? '';
  return (ROUTES as readonly string[]).includes(name) ? (name as Route) : 'practice';
}
