import { useEffect, useMemo, useState } from 'react';
import { defaultArch, type OptimizerType } from '../engine';
import { FINE_TUNE_DEFAULTS } from '../data/baseModel';
import { listSamples } from '../data/db';
import { useDataset } from '../state/dataset';
import { useModels } from '../state/models';
import { useTraining } from '../state/training';
import { Columns } from '../ui/Columns';
import { CheckField, NumberField, Row, SelectField } from '../ui/Field';
import { downloadText, timestampForFile } from '../ui/files';
import { Screen } from '../ui/Screen';
import { Section } from '../ui/Section';
import { BarChart } from '../viz/BarChart';
import { ConfusionMatrix } from '../viz/ConfusionMatrix';
import { Histogram } from '../viz/Histogram';
import { LineChart } from '../viz/LineChart';
import { buildArrays, classesWithSamples } from './train/buildData';
import { NetworkSection } from './train/NetworkSection';
import styles from './Train.module.css';

const NO_CLASSES: string[] = [];

const OPTIMIZERS: { value: OptimizerType; label: string }[] = [
  { value: 'adam', label: 'Adam' },
  { value: 'momentum', label: 'Momentum' },
  { value: 'sgd', label: 'SGD' },
];

const fmt = (v: number | null | undefined, digits = 3) =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(digits);
const pct = (v: number | null | undefined) =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(1)} %`;

function useClassLabel() {
  const classes = useDataset((s) => s.classes);
  return useMemo(() => {
    const map = new Map(classes.map((c) => [c.id, c.label]));
    return (id: string) => map.get(id) ?? id.replace(/^custom:/, '');
  }, [classes]);
}

/** Loads samples from IndexedDB into the worker, starting from scratch or from a saved model. */
function DataSection() {
  const { classes, counts, sessions, loaded, load } = useDataset();
  const models = useModels((s) => s.models);
  const base = useModels((s) => s.base);
  const training = useTraining();
  const [source, setSource] = useState<string>('scratch');
  const [message, setMessage] = useState<string | null>(null);
  const label = useClassLabel();

  useEffect(() => {
    if (!loaded) void load();
  }, [loaded, load]);

  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const classCount = Object.keys(counts).length;

  async function prepare() {
    const samples = await listSamples();
    let classIds: string[];
    if (source === 'scratch') {
      classIds = classesWithSamples(classes, samples);
      if (classIds.length < 2) {
        setMessage('Record at least two classes first.');
        return;
      }
      training.init(defaultArch(classIds.length), training.config.seed, classIds);
    } else {
      const record = source === base?.id ? base : models.find((m) => m.id === source);
      if (!record) return;
      // Fine-tuning the base model: lower learning rate, first layer frozen (PLAN M7).
      if (record === base) training.setConfig(FINE_TUNE_DEFAULTS);
      const parsed = JSON.parse(record.json) as { classes?: unknown };
      classIds = Array.isArray(parsed.classes)
        ? parsed.classes.filter((c): c is string => typeof c === 'string')
        : [];
      training.loadModel(record.json);
    }
    const data = buildArrays(samples, classIds);
    if (data.y.length === 0) {
      setMessage('No samples match the model classes.');
      return;
    }
    setMessage(`${data.y.length} samples in ${classIds.length} classes: ${classIds.map(label).join(' ')}`);
    training.setData(data.X, data.y, data.sessionIds, data.sampleIds);
  }

  return (
    <Section index={1} label="data">
      <Row label="Samples" meta={total} />
      <Row label="Classes with samples" meta={classCount} />
      <Row label="Sessions" meta={sessions.length} />
      <div className={styles.stack}>
        <SelectField
          label="Start from"
          value={source}
          options={[
            { value: 'scratch', label: 'New model' },
            ...(base ? [{ value: base.id, label: 'ISL base model (fine-tune)' }] : []),
            ...models.map((m) => ({ value: m.id, label: m.name })),
          ]}
          onChange={setSource}
        />
        <button type="button" className="btn" onClick={() => void prepare()} disabled={total === 0}>
          Load samples
        </button>
        {total === 0 && <p className={styles.note}>No samples yet. Record some on the Collect screen.</p>}
        {message && <p className={styles.note}>{message}</p>}
      </div>
    </Section>
  );
}

function HyperparameterSection() {
  const config = useTraining((s) => s.config);
  const setConfig = useTraining((s) => s.setConfig);
  const running = useTraining((s) => s.state?.status === 'running');
  return (
    <Section index={2} label="hyperparameters">
      <div className={styles.grid}>
        <SelectField
          label="Optimizer"
          value={config.optimizer}
          options={OPTIMIZERS}
          onChange={(optimizer) => setConfig({ optimizer })}
          disabled={running}
        />
        <NumberField
          label="Learning rate"
          value={config.lr}
          min={0}
          step={0.0001}
          onChange={(lr) => setConfig({ lr })}
          disabled={running}
        />
        <NumberField
          label="Batch size"
          value={config.batch}
          min={1}
          max={1024}
          step={1}
          onChange={(batch) => setConfig({ batch: Math.round(batch) })}
          disabled={running}
        />
        <NumberField
          label="Epochs"
          value={config.epochs}
          min={1}
          max={1000}
          step={1}
          onChange={(epochs) => setConfig({ epochs: Math.round(epochs) })}
          disabled={running}
        />
        <NumberField
          label="L2"
          value={config.l2}
          min={0}
          step={0.0001}
          onChange={(l2) => setConfig({ l2 })}
          disabled={running}
        />
        <NumberField
          label="Validation share"
          value={config.valFraction}
          min={0}
          max={0.9}
          step={0.05}
          onChange={(valFraction) => setConfig({ valFraction })}
          disabled={running}
        />
        <NumberField
          label="Early stop patience"
          value={config.patience}
          min={0}
          step={1}
          onChange={(patience) => setConfig({ patience: Math.round(patience) })}
          disabled={running}
        />
        <NumberField
          label="Seed"
          value={config.seed}
          min={0}
          step={1}
          onChange={(seed) => setConfig({ seed: Math.round(seed) })}
          disabled={running}
        />
      </div>
      <CheckField
        label="Freeze first layer"
        checked={config.freezeFirst}
        onChange={(freezeFirst) => setConfig({ freezeFirst })}
        disabled={running}
      />
    </Section>
  );
}

function ControlsSection() {
  const { state, progress, start, pause, step, reset, exportModel, history, error } = useTraining();
  const saveModel = useModels((s) => s.save);
  const [saved, setSaved] = useState<string | null>(null);
  const status = state?.status ?? 'empty';
  const canRun = status === 'ready' || status === 'paused';
  const last = history.at(-1);

  async function save() {
    const json = await exportModel();
    const name = `Model ${new Date().toLocaleString()}`;
    await saveModel(name, json, {
      valAcc: last?.valAcc ?? null,
      trainAcc: last?.acc ?? null,
      samples: (state?.trainRows ?? 0) + (state?.valRows ?? 0),
    });
    setSaved(`Saved as "${name}". Practice now uses it.`);
  }

  return (
    <Section index={3} label="run">
      <div className={styles.buttons}>
        {status === 'running' ? (
          <button type="button" className="btn" onClick={pause}>
            Pause
          </button>
        ) : (
          <button type="button" className="btn" onClick={start} disabled={!canRun}>
            Start
          </button>
        )}
        <button type="button" className="btn btn-secondary" onClick={step} disabled={!canRun}>
          Step
        </button>
        <button type="button" className="btn btn-secondary" onClick={reset} disabled={status === 'empty'}>
          Reset
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() => void save()}
          disabled={status === 'empty' || status === 'running'}
        >
          Save model
        </button>
      </div>
      <div className={styles.stats} aria-live="polite">
        <Row label="Status" meta={status} />
        <Row
          label="Epoch"
          meta={
            progress ? `${progress.epoch + 1} · batch ${progress.batch + 1}/${progress.batchesPerEpoch}` : '—'
          }
        />
        <Row label="Step" meta={progress?.step ?? 0} />
        <Row label="Train loss" meta={fmt(progress?.loss)} />
        <Row label="Val loss" meta={fmt(progress?.valLoss)} />
        <Row label="Val accuracy" meta={pct(progress?.valAcc)} />
        <Row
          label="Train / val rows"
          meta={state ? `${state.trainRows} / ${state.valRows} (${state.valSessions} sessions)` : '—'}
        />
        <Row label="Parameters" meta={state?.paramCount ?? 0} />
      </div>
      {state && state.valRows === 0 && state.trainRows > 0 && (
        <p className={styles.note}>No validation set. Record at least two sessions per class to validate.</p>
      )}
      {saved && <p className={styles.note}>{saved}</p>}
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}
    </Section>
  );
}

function CurvesSection() {
  const history = useTraining((s) => s.history);
  const runKey = useTraining((s) => s.state?.arch);
  const x = history.map((h) => h.epoch + 1);
  const valLoss = history.filter((h) => h.valLoss !== null);
  const valAcc = history.filter((h) => h.valAcc !== null);
  const resetKey = history.length === 0 ? `empty-${String(Boolean(runKey))}` : 'run';
  return (
    <Section index={5} label="curves">
      <LineChart
        ariaLabel="Loss per epoch, train and validation"
        resetKey={resetKey}
        xLabel="epoch"
        yScale="log"
        series={[
          { id: 'loss', label: 'Train loss', x, y: history.map((h) => h.loss) },
          {
            id: 'valLoss',
            label: 'Val loss',
            variant: 'dashed',
            x: valLoss.map((h) => h.epoch + 1),
            y: valLoss.map((h) => h.valLoss ?? 0),
          },
        ]}
      />
      <LineChart
        ariaLabel="Accuracy per epoch, train and validation"
        resetKey={resetKey}
        xLabel="epoch"
        yDomain={[0, 1]}
        formatY={(v) => `${Math.round(v * 100)} %`}
        series={[
          { id: 'acc', label: 'Train accuracy', x, y: history.map((h) => h.acc) },
          {
            id: 'valAcc',
            label: 'Val accuracy',
            variant: 'dashed',
            x: valAcc.map((h) => h.epoch + 1),
            y: valAcc.map((h) => h.valAcc ?? 0),
          },
        ]}
      />
    </Section>
  );
}

function ConfusionSection() {
  const last = useTraining((s) => s.lastEpoch);
  const classes = useTraining((s) => s.state?.classes ?? NO_CLASSES);
  const rowSampleIds = useTraining((s) => s.rowSampleIds);
  const label = useClassLabel();
  const [cell, setCell] = useState<{ t: number; p: number } | null>(null);

  const misclassified = useMemo(() => {
    if (!last || !cell) return [];
    const out: string[] = [];
    for (let i = 0; i < last.evalRows.length; i++) {
      const row = last.evalRows[i]!;
      if (last.evalPred[i] === cell.p && last.evalTrue[i] === cell.t) out.push(rowSampleIds[row] ?? '');
    }
    return out.filter(Boolean);
  }, [last, cell, rowSampleIds]);

  return (
    <Section index={6} label="confusion">
      {last ? (
        <>
          <p className={styles.note}>
            Rows are the true class, columns the prediction, on the{' '}
            {last.on === 'val' ? 'validation' : 'training'} set. Select a cell to list its samples.
          </p>
          <ConfusionMatrix
            counts={last.confusion}
            labels={classes.map(label)}
            onCellClick={(t, p) => setCell({ t, p })}
            ariaLabel="Confusion matrix"
          />
          {cell && (
            <div className={styles.cellList}>
              <p>
                True {label(classes[cell.t] ?? '')}, predicted {label(classes[cell.p] ?? '')}:{' '}
                <span className="num">{misclassified.length}</span> samples
              </p>
              <ul>
                {misclassified.slice(0, 50).map((id) => (
                  <li key={id}>
                    <a href={`#/explain?sample=${encodeURIComponent(id)}`}>Explain sample {id.slice(0, 8)}</a>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      ) : (
        <p className={styles.note}>The matrix appears after the first epoch.</p>
      )}
    </Section>
  );
}

function PerClassSection() {
  const last = useTraining((s) => s.lastEpoch);
  const classes = useTraining((s) => s.state?.classes ?? NO_CLASSES);
  const datasetCounts = useDataset((s) => s.counts);
  const label = useClassLabel();
  return (
    <>
      <Section index={7} label="per-class accuracy">
        {last ? (
          <BarChart
            ariaLabel="Recall per class"
            valueLabel="recall"
            max={1}
            formatValue={(v) => `${Math.round(v * 100)} %`}
            data={classes.map((c, i) => ({ label: label(c), value: last.recall[i] ?? 0 }))}
          />
        ) : (
          <p className={styles.note}>Appears after the first epoch.</p>
        )}
      </Section>
      <Section index={8} label="samples per class">
        <BarChart
          ariaLabel="Samples per class"
          valueLabel="samples"
          formatValue={(v) => String(Math.round(v))}
          data={Object.entries(datasetCounts).map(([id, n]) => ({ label: label(id), value: n }))}
        />
      </Section>
    </>
  );
}

function WeightsSection() {
  const snapshot = useTraining((s) => s.snapshot);
  const gradHistory = useTraining((s) => s.gradHistory);
  const layers = snapshot?.histograms.length ?? 0;
  const steps = gradHistory.map((_, i) => i);
  return (
    <>
      <Section index={9} label="weights">
        {snapshot ? (
          snapshot.histograms.map((h, i) => {
            const bins = h.counts.length;
            const edges = Array.from({ length: bins + 1 }, (_, k) => h.min + ((h.max - h.min) * k) / bins);
            return (
              <div key={i} className={styles.hist}>
                <span className={styles.histLabel}>Layer {i + 1}</span>
                <Histogram
                  ariaLabel={`Weight histogram, layer ${i + 1}`}
                  data={{ edges, counts: h.counts }}
                />
              </div>
            );
          })
        ) : (
          <p className={styles.note}>Load samples to see the weights.</p>
        )}
      </Section>
      <Section index={10} label="gradient norms">
        {gradHistory.length > 0 ? (
          <LineChart
            ariaLabel="Gradient L2 norm per layer over recent snapshots"
            resetKey={gradHistory.length < 2 ? 'start' : 'run'}
            yScale="log"
            xLabel="snapshot"
            series={Array.from({ length: layers }, (_, l) => ({
              id: `g${l}`,
              label: `Layer ${l + 1}`,
              variant: (['solid', 'dashed', 'dotted'] as const)[l % 3],
              x: steps,
              y: gradHistory.map((g) => Math.max(g[l] ?? 0, 1e-8)),
            }))}
          />
        ) : (
          <p className={styles.note}>Shows vanishing or exploding gradients while training.</p>
        )}
      </Section>
    </>
  );
}

export function TrainScreen() {
  const loadModels = useModels((s) => s.load);
  const modelsLoaded = useModels((s) => s.loaded);
  useEffect(() => {
    if (!modelsLoaded) void loadModels();
  }, [modelsLoaded, loadModels]);

  const lastExport = useTraining((s) => s.exportModel);
  return (
    <Screen title="Train">
      <Columns
        left={
          <>
            <DataSection />
            <HyperparameterSection />
          </>
        }
        main={
          <>
            <ControlsSection />
            <NetworkSection index={4} />
            <CurvesSection />
            <ConfusionSection />
          </>
        }
        right={
          <>
            <PerClassSection />
            <WeightsSection />
            <ModelsSection onExport={lastExport} />
          </>
        }
      />
    </Screen>
  );
}

function ModelsSection({ onExport }: { onExport: () => Promise<string> }) {
  const { models: saved, base, active, activate, remove, importFile } = useModels();
  const models = useMemo(() => (base ? [base, ...saved] : saved), [base, saved]);
  const status = useTraining((s) => s.state?.status ?? 'empty');
  const [error, setError] = useState<string | null>(null);
  return (
    <Section index={11} label="models">
      {models.length === 0 && <p className={styles.note}>No saved models yet.</p>}
      <ul className={styles.models}>
        {models.map((m) => (
          <li key={m.id}>
            <span className={m.id === active?.id ? styles.activeModel : undefined}>
              {m.name}
              {m.id === active?.id ? ' (in use)' : ''}
            </span>
            <span className="num">{pct(m.metrics.valAcc)}</span>
            <span className={styles.modelButtons}>
              {m.id !== active?.id && (
                <button type="button" className="btn btn-secondary" onClick={() => void activate(m.id)}>
                  Use
                </button>
              )}
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() =>
                  downloadText(`handnet-model-${timestampForFile(new Date(m.createdAt))}.json`, m.json)
                }
              >
                Export
              </button>
              {m.id !== base?.id && (
                <button type="button" className="btn btn-secondary" onClick={() => void remove(m.id)}>
                  Delete
                </button>
              )}
            </span>
          </li>
        ))}
      </ul>
      <div className={styles.buttons}>
        <label className="btn btn-secondary">
          Import model
          <input
            type="file"
            accept="application/json,.json"
            className="visually-hidden"
            onChange={(e) => {
              const file = e.currentTarget.files?.[0];
              e.currentTarget.value = '';
              if (!file) return;
              void file
                .text()
                .then((t) => importFile(t, file.name.replace(/\.json$/, '')))
                .then(() => setError(null))
                .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
            }}
          />
        </label>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={status === 'empty' || status === 'running'}
          onClick={() =>
            void onExport().then((json) => downloadText(`handnet-model-${timestampForFile()}.json`, json))
          }
        >
          Export current
        </button>
      </div>
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}
    </Section>
  );
}
