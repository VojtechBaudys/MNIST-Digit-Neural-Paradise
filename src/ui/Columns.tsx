import type { ReactNode } from 'react';
import styles from './Columns.module.css';

/** The 3-column screen row from DESIGN.md (1 1 260px / 3 1 480px / 1 1 280px). Wraps on narrow screens. */
export function Columns({ left, main, right }: { left: ReactNode; main: ReactNode; right: ReactNode }) {
  return (
    <div className={styles.row}>
      <div className={styles.left}>{left}</div>
      <div className={styles.main}>{main}</div>
      <div className={styles.right}>{right}</div>
    </div>
  );
}
