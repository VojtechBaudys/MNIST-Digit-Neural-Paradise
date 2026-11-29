import { useEffect, useMemo, useState, type KeyboardEvent, type ReactNode } from 'react';
import { traceSample, type SampleTrace, type Sequential } from '../../engine';
import type { ExplainInput } from '../../state/explainInput';
import { Columns } from '../../ui/Columns';
import { NumberField, Row, SelectField } from '../../ui/Field';
import { Section } from '../../ui/Section';
import { fmt, fmtPct } from './format';
import { STEPS, STEP_COUNT, clampStep, nextStep, prevStep, stepAnnouncement, stepForKey } from './steps';
import {
  BackwardStep,
  InputStep,
  LayerStep,
  LossStep,
  SoftmaxStep,
  UpdateStep,
  neuronName,
} from './StepViews';
import { buildExplainView, defaultNeuron, type ExplainView } from './view';
import styles from './Explain.module.css';

const DEFAULT_LR = 0.05;

interface ExplainSessionProps {
  input: ExplainInput;
  model: Sequential;
  modelName: string;
  /** Model class ids, in output order. */
  classes: readonly string[];
  /** Display labels for `classes`. */
  classLabels: readonly string[];
  step: number;
  onStep: (step: number) => void;
  /** Rendered in the left column under the input controls. */
  inputControls: ReactNode;
}

function argmax(v: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if ((v[i] ?? -Infinity) > (v[best] ?? -Infinity)) best = i;
  return best;
}

const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Keys typed into these elements are theirs, not the stepper's. */
function ownsArrowKeys(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    ['INPUT', 'SELECT', 'TEXTAREA', 'CANVAS'].includes(target.tagName) ||
    target.closest('[role="slider"]') !== null
  );
}

/** The stepper for one input: one trace, six steps, all numbers from `buildExplainView`. */
export function ExplainSession({
  input,
  model,
  modelName,
  classes,
  classLabels,
  step,
  onStep,
  inputControls,
}: ExplainSessionProps) {
  const [trueOverride, setTrueOverride] = useState<number | null>(null);
  const [layer, setLayer] = useState(0);
  const [neuron, setNeuron] = useState<number | null>(null);
  const [lr, setLr] = useState(DEFAULT_LR);

  // Default true class: the input's class if the model knows it, else the prediction.
  const defaultTrue = useMemo((): { index: number; known: boolean } | { error: string } => {
    const known = input.classId === null ? -1 : classes.indexOf(input.classId);
    if (known >= 0) return { index: known, known: true };
    try {
      return { index: argmax(model.predict(input.features)), known: false };
    } catch (e) {
      return { error: errorMessage(e) };
    }
  }, [input, classes, model]);

  const yTrue = trueOverride ?? ('index' in defaultTrue ? defaultTrue.index : 0);

  const traced = useMemo((): { trace: SampleTrace } | { error: string } => {
    if ('error' in defaultTrue) return { error: defaultTrue.error };
    try {
      return { trace: traceSample(model, input.features, yTrue) };
    } catch (e) {
      return { error: errorMessage(e) };
    }
  }, [model, input, yTrue, defaultTrue]);

  const trace = 'trace' in traced ? traced.trace : null;
  const layerTrace = trace?.layers[Math.min(layer, trace.layers.length - 1)] ?? null;
  const unit = layerTrace ? Math.min(neuron ?? defaultNeuron(layerTrace), layerTrace.units - 1) : 0;
  const preview = useMemo(() => (trace ? trace.applyUpdatePreview(lr) : null), [trace, lr]);
  const view: ExplainView | null = useMemo(
    () =>
      trace && layerTrace && preview
        ? buildExplainView(trace, { layer: layerTrace.index, neuron: unit, lr, classLabels }, preview)
        : null,
    [trace, layerTrace, unit, lr, classLabels, preview],
  );

  // ← and → move through the steps unless a control owns the arrow keys.
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      if (ownsArrowKeys(e.target)) return;
      const next = stepForKey(e.key, step);
      if (next !== null && next !== step) {
        e.preventDefault();
        onStep(next);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [step, onStep]);

  const onStepListKey = (e: KeyboardEvent<HTMLOListElement>) => {
    if (e.key !== 'Home' && e.key !== 'End') return;
    const next = stepForKey(e.key, step);
    if (next === null) return;
    e.preventDefault();
    onStep(next);
    const buttons = e.currentTarget.querySelectorAll('button');
    buttons[next]?.focus();
  };

  const classOptions = classes.map((id, i) => ({ value: String(i), label: classLabels[i] ?? id }));
  const s = clampStep(step);
  const atStart = s === 0;
  const atEnd = s === STEP_COUNT - 1;

  const left = (
    <Section index={1} label="input">
      <Row label="Model" meta={modelName} />
      <Row label="Source" meta={input.label ?? (input.source === 'practice' ? 'Practice frame' : 'Sample')} />
      {inputControls}
      <div className={styles.stack}>
        <SelectField
          label="True class"
          value={String(yTrue)}
          options={classOptions}
          onChange={(v) => setTrueOverride(Number(v))}
        />
        {'known' in defaultTrue && !defaultTrue.known && trueOverride === null && (
          <p className={styles.note}>
            {input.classId === null
              ? 'The true class is unknown, so it starts as the prediction. Choose the class you meant.'
              : 'The model does not know this class, so it starts as the prediction.'}
          </p>
        )}
      </div>
    </Section>
  );

  if (!trace || !view || !layerTrace) {
    return (
      <Columns
        left={left}
        main={
          <Section index={2} label="steps">
            <p className={styles.error} role="alert">
              {'error' in traced ? `This input cannot be explained with the model. ${traced.error}` : ''}
            </p>
          </Section>
        }
        right={null}
      />
    );
  }

  const stepView = [InputStep, LayerStep, SoftmaxStep, LossStep, BackwardStep, UpdateStep][s] ?? InputStep;
  const StepView = stepView;

  return (
    <Columns
      left={left}
      main={
        <Section index={2} label="steps">
          <nav aria-label="Explain steps">
            <ol className={styles.steps} onKeyDown={onStepListKey}>
              {STEPS.map((st, i) => (
                <li key={st.id}>
                  <button
                    type="button"
                    className={styles.stepButton}
                    aria-current={i === s ? 'step' : undefined}
                    onClick={() => onStep(i)}
                  >
                    <span className={styles.stepNum}>{i + 1}</span>
                    {st.title}
                  </button>
                </li>
              ))}
            </ol>
          </nav>
          <div className={styles.nav}>
            <button
              type="button"
              className="btn btn-secondary"
              aria-disabled={atStart}
              onClick={() => !atStart && onStep(prevStep(s))}
            >
              Previous
            </button>
            <button
              type="button"
              className="btn"
              aria-disabled={atEnd}
              onClick={() => !atEnd && onStep(nextStep(s))}
            >
              Next
            </button>
            <span className={styles.note}>Use ← and → to move between steps.</span>
          </div>
          <h3 className={styles.stepTitle} aria-live="polite" data-testid="step-title">
            {stepAnnouncement(s)}
          </h3>
          <StepView view={view} />
        </Section>
      }
      right={
        <ExplainDetails
          view={view}
          trace={trace}
          layer={layerTrace.index}
          unit={unit}
          lr={lr}
          onLayer={(l) => {
            setLayer(l);
            setNeuron(null);
          }}
          onNeuron={setNeuron}
          onLr={setLr}
        />
      }
    />
  );
}

function ExplainDetails({
  view,
  trace,
  layer,
  unit,
  lr,
  onLayer,
  onNeuron,
  onLr,
}: {
  view: ExplainView;
  trace: SampleTrace;
  layer: number;
  unit: number;
  lr: number;
  onLayer: (layer: number) => void;
  onNeuron: (unit: number) => void;
  onLr: (lr: number) => void;
}) {
  const layerTrace = trace.layers[layer];
  const lastIndex = trace.layers.length - 1;
  const layerOptions = trace.layers.map((l) => ({
    value: String(l.index),
    label: `Layer ${l.index + 1} · ${l.units} units${l.index === lastIndex ? ', output' : ''}`,
  }));
  const unitOptions = Array.from({ length: layerTrace?.units ?? 0 }, (_, j) => ({
    value: String(j),
    label: `Unit ${j} · a ${fmt(layerTrace?.a[j] ?? Number.NaN, 3)}`,
  }));
  return (
    <Section index={3} label="neuron">
      <p className={styles.note}>Steps 2, 5 and 6 follow this unit. It starts as the most active one.</p>
      <div className={styles.stack}>
        <SelectField
          label="Layer"
          value={String(layer)}
          options={layerOptions}
          onChange={(v) => onLayer(Number(v))}
        />
        <SelectField
          label="Unit"
          value={String(unit)}
          options={unitOptions}
          onChange={(v) => onNeuron(Number(v))}
        />
        <NumberField
          label="Learning rate (step 6)"
          value={lr}
          min={0}
          step={0.01}
          onChange={(v) => {
            if (v > 0) onLr(v);
          }}
        />
      </div>
      <div className={styles.stack}>
        <Row label="Selected" meta={neuronName(view.neuron)} />
        <Row label="Prediction" meta={view.softmax.predictedLabel} />
        <Row label="True class" meta={view.loss.trueLabel} />
        <Row label={`p(${view.loss.trueLabel})`} meta={fmtPct(view.loss.pTrue)} />
        <Row label="Loss" meta={fmt(view.loss.loss, 6)} />
        <Row label="Loss after one step" meta={fmt(view.update.lossAfter, 6)} />
      </div>
    </Section>
  );
}
