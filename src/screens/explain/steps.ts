/** The six Explain steps (PLAN.md 2.5) and pure navigation helpers. */

export const STEPS = [
  { id: 'input', title: 'Input' },
  { id: 'layer', title: 'Layer by layer' },
  { id: 'softmax', title: 'Softmax' },
  { id: 'loss', title: 'Loss' },
  { id: 'backward', title: 'Backward' },
  { id: 'update', title: 'Update' },
] as const;

export type StepId = (typeof STEPS)[number]['id'];

export const STEP_COUNT = STEPS.length;

/** Clamps a step index to 0..STEP_COUNT-1. */
export function clampStep(step: number): number {
  if (!Number.isFinite(step)) return 0;
  return Math.min(STEP_COUNT - 1, Math.max(0, Math.trunc(step)));
}

export const nextStep = (step: number) => clampStep(step + 1);
export const prevStep = (step: number) => clampStep(step - 1);

/** The step a key press moves to, or null when the key does not navigate. */
export function stepForKey(key: string, step: number): number | null {
  switch (key) {
    case 'ArrowRight':
      return nextStep(step);
    case 'ArrowLeft':
      return prevStep(step);
    case 'Home':
      return 0;
    case 'End':
      return STEP_COUNT - 1;
    default:
      return null;
  }
}

/** e.g. "Step 3 of 6: Softmax". */
export function stepAnnouncement(step: number): string {
  const s = clampStep(step);
  return `Step ${s + 1} of ${STEP_COUNT}: ${STEPS[s]?.title ?? ''}`;
}
