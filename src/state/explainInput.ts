import { create } from 'zustand';

/**
 * A feature vector handed to Explain mode by another screen.
 *
 * Usage from Practice (a frozen current frame):
 *
 * ```ts
 * useExplainInput.getState().setExplainInput({ features, classId: targetLetter, source: 'practice' });
 * window.location.hash = '#/explain';
 * ```
 *
 * `features` is the normalized 63-number vector. `classId` is the class the user meant to sign
 * (a class id such as `'A'` or `'custom:wave'`), or null when unknown; Explain then lets the user
 * pick the true class and defaults to the predicted one. A `#/explain?sample=<id>` hash takes
 * precedence over this store.
 */
export interface ExplainInput {
  features: Float32Array;
  classId: string | null;
  source: 'sample' | 'practice';
  /** Optional short description shown on the Explain screen, e.g. "Frame from Practice". */
  label?: string;
}

interface ExplainInputState {
  input: ExplainInput | null;
  setExplainInput: (input: ExplainInput | null) => void;
}

export const useExplainInput = create<ExplainInputState>((set) => ({
  input: null,
  setExplainInput: (input) => set({ input }),
}));
