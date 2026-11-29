import { useEffect, useMemo, useState } from 'react';
import { useDataset } from '../state/dataset';
import { useModels } from '../state/models';
import { Columns } from '../ui/Columns';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';
import { ExplainSession } from './explain/ExplainSession';
import { SamplePicker } from './explain/SamplePicker';
import { useExplainSource, type SourceState } from './explain/useExplainSource';
import styles from './explain/Explain.module.css';

const NO_CLASSES: readonly string[] = [];

function useClassLabel() {
  const classes = useDataset((s) => s.classes);
  return useMemo(() => {
    const map = new Map(classes.map((c) => [c.id, c.label]));
    return (id: string) => map.get(id) ?? id.replace(/^custom:/, '');
  }, [classes]);
}

function sourceMessage(source: SourceState): string | null {
  switch (source.status) {
    case 'loading':
      return 'Loading the sample.';
    case 'missing':
      return 'That sample is no longer stored. Choose another one.';
    case 'error':
      return `The sample could not be loaded. ${source.message}`;
    case 'none':
      return 'Choose a sample to explain, or open Explain from Practice or from the confusion matrix on Train.';
    default:
      return null;
  }
}

/** Explain mode (PLAN 2.5): one sample through the network, step by step. */
export function ExplainScreen() {
  const modelsLoaded = useModels((s) => s.loaded);
  const loadModels = useModels((s) => s.load);
  const active = useModels((s) => s.active);
  const datasetLoaded = useDataset((s) => s.loaded);
  const loadDataset = useDataset((s) => s.load);
  const label = useClassLabel();
  const source = useExplainSource();
  const [step, setStep] = useState(0);

  useEffect(() => {
    if (!modelsLoaded) void loadModels();
  }, [modelsLoaded, loadModels]);
  useEffect(() => {
    if (!datasetLoaded) void loadDataset();
  }, [datasetLoaded, loadDataset]);

  const classes = active?.classes ?? NO_CLASSES;
  const classLabels = useMemo(() => classes.map(label), [classes, label]);
  const currentSample = source.status === 'ready' ? source.sampleId : null;
  const picker = (
    <div className={styles.stack}>
      <p className={styles.note}>Choose a stored sample.</p>
      <SamplePicker label={label} currentId={currentSample} />
    </div>
  );

  if (!modelsLoaded) {
    return (
      <Screen title="Explain">
        <p className={styles.note}>Loading the model.</p>
      </Screen>
    );
  }

  if (!active) {
    return (
      <Screen title="Explain">
        <Columns
          left={null}
          main={
            <Section index={1} label="model">
              <p className={styles.lead}>
                Explain needs a trained model. Train one on the <a href="#/train">Train</a> screen and select
                Save model.
              </p>
            </Section>
          }
          right={null}
        />
      </Screen>
    );
  }

  return (
    <Screen title="Explain">
      {source.status === 'ready' ? (
        <ExplainSession
          key={`${source.key}|${active.id}`}
          input={source.input}
          model={active.model}
          classes={classes}
          classLabels={classLabels}
          step={step}
          onStep={setStep}
          modelName={active.name}
          inputControls={picker}
        />
      ) : (
        <Columns
          left={
            <Section index={1} label="input">
              {picker}
            </Section>
          }
          main={
            <Section index={2} label="steps">
              <p className={styles.lead} aria-live="polite">
                {sourceMessage(source)}
              </p>
            </Section>
          }
          right={null}
        />
      )}
    </Screen>
  );
}
