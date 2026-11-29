/**
 * The ISL fingerspelling classes for v1: the 23 static letters (A–Z without the
 * moving letters J, X and Z) plus `none` for "no letter / relaxed hand".
 */
export const MOVING_LETTERS = ['J', 'X', 'Z'] as const;

export const ISL_STATIC_LETTERS: readonly string[] = Array.from({ length: 26 }, (_, i) =>
  String.fromCharCode(65 + i),
).filter((l) => !(MOVING_LETTERS as readonly string[]).includes(l));

export const NONE_CLASS_ID = 'none';

export interface ClassDef {
  /** Stable id, used in samples and model files. Letters use the letter itself. */
  id: string;
  /** Shown in the UI. */
  label: string;
  /** Part of the ISL preset (cannot be deleted). */
  builtin: boolean;
}

export const ISL_PRESET: readonly ClassDef[] = [
  ...ISL_STATIC_LETTERS.map((l) => ({ id: l, label: l, builtin: true })),
  { id: NONE_CLASS_ID, label: 'none', builtin: true },
];

const CUSTOM_ID = /^[a-z0-9][a-z0-9 _-]{0,31}$/i;

/** Validates a user-supplied class name and returns a ClassDef, or an error message. */
export function makeCustomClass(name: string, existing: readonly ClassDef[]): ClassDef | string {
  const label = name.trim();
  if (!CUSTOM_ID.test(label)) return 'Use 1 to 32 letters, digits, spaces, - or _.';
  const id = `custom:${label.toLowerCase()}`;
  if (existing.some((c) => c.id === id || c.label.toLowerCase() === label.toLowerCase())) {
    return 'That class already exists.';
  }
  return { id, label, builtin: false };
}
