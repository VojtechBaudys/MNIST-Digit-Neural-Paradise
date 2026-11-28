import type { ReactNode } from 'react';
import styles from './Section.module.css';

interface SectionProps {
  index: number;
  label: string;
  children?: ReactNode;
  className?: string;
}

/** A DESIGN.md section: 3px top rule, a "01 / label" heading, no box. */
export function Section({ index, label, children, className }: SectionProps) {
  const id = `section-${label.replace(/\s+/g, '-')}`;
  return (
    <section className={`${styles.section} ${className ?? ''}`} aria-labelledby={id}>
      <h2 id={id} className={styles.label}>
        {String(index).padStart(2, '0')}
        {' / '}
        {label}
      </h2>
      {children}
    </section>
  );
}
