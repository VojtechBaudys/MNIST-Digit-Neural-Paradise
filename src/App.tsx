import { useEffect, useState } from 'react';
import { parseRoute, ROUTE_LABELS, ROUTES, type Route } from './routes';
import { CollectScreen } from './screens/Collect';
import { ExplainScreen } from './screens/Explain';
import { LiveScreen } from './screens/Live';
import { PracticeScreen } from './screens/Practice';
import { TrainScreen } from './screens/Train';
import { ErrorBoundary } from './ui/ErrorBoundary';
import styles from './App.module.css';

const SCREENS: Record<Route, () => React.JSX.Element> = {
  practice: PracticeScreen,
  live: LiveScreen,
  collect: CollectScreen,
  train: TrainScreen,
  explain: ExplainScreen,
};

function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));
  useEffect(() => {
    const onHash = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  return route;
}

export function App() {
  const route = useRoute();
  const ScreenComponent = SCREENS[route];

  useEffect(() => {
    document.title = `${ROUTE_LABELS[route]} · handnet`;
  }, [route]);

  return (
    <div className={styles.page}>
      <a
        className={styles.skip}
        href="#main"
        onClick={(e) => {
          // The hash is used for routing, so move focus instead of navigating.
          e.preventDefault();
          document.getElementById('main')?.focus();
        }}
      >
        Skip to content
      </a>
      <header className={styles.header}>
        <a className={styles.brand} href="#/practice">
          handnet
        </a>
        <nav className={styles.nav} aria-label="Main">
          <ul>
            {ROUTES.map((r) => (
              <li key={r}>
                <a
                  href={`#/${r}`}
                  className={`${styles.link} ${r === route ? styles.active : ''}`}
                  aria-current={r === route ? 'page' : undefined}
                >
                  {ROUTE_LABELS[r]}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      </header>
      <main id="main" tabIndex={-1}>
        <ErrorBoundary key={route}>
          <ScreenComponent />
        </ErrorBoundary>
      </main>
    </div>
  );
}
