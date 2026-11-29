import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

/** Keeps a crash in one screen from blanking the whole app. */
export class ErrorBoundary extends Component<Props, State> {
  override state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(error, info.componentStack);
  }

  override render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div role="alert" style={{ maxWidth: '60ch', display: 'grid', gap: 'var(--s3)' }}>
        <h1 style={{ font: '800 48px/0.95 var(--font-sans)', letterSpacing: '-0.03em' }}>
          Something went wrong
        </h1>
        <p>This screen stopped working. Your samples and models are still stored in this browser.</p>
        <p className="num" style={{ color: 'var(--dim)', fontSize: 12 }}>
          {error.message}
        </p>
        <div>
          <button type="button" className="btn" onClick={() => window.location.reload()}>
            Reload the page
          </button>
        </div>
      </div>
    );
  }
}
