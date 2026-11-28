import type { ReactNode } from 'react';
import styles from './Screen.module.css';

/** A screen with its single page title. */
export function Screen({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={styles.screen}>
      <h1 className={styles.title}>{title}</h1>
      {children}
    </div>
  );
}
