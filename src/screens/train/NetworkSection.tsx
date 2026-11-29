import { useEffect, useMemo, useRef, useState } from 'react';
import { Sequential } from '../../engine';
import { liveHand } from '../../features/liveHand';
import { useCamera } from '../../features/useCamera';
import { useDataset } from '../../state/dataset';
import { useModels } from '../../state/models';
import { useTraining } from '../../state/training';
import { CameraPanel } from '../../ui/CameraPanel';
import { CheckField, SelectField } from '../../ui/Field';
import { Section } from '../../ui/Section';
import {
  NetworkGraph,
  type GraphMode,
  type NetworkData,
  type NetworkGraphHandle,
  type NodeInfo,
} from '../../viz/NetworkGraph';
import { dataFromModel, dataFromSnapshot, liveActivations, loadSnapshotInto } from './graphData';
import styles from './NetworkSection.module.css';

const MODES: { value: GraphMode; label: string }[] = [
  { value: 'weights', label: 'Weights' },
  { value: 'gradients', label: 'Gradients' },
  { value: 'live', label: 'Live camera' },
];

const fmt = (v: number | null) => (v === null ? '—' : v.toFixed(3));

function NodeDetails({ info }: { info: NodeInfo | null }) {
  if (!info)
    return <p className={styles.note}>Hover or focus a node to see its value, bias and strongest weights.</p>;
  return (
    <div className={styles.details}>
      <p>
        <strong>{info.label}</strong> <span className="num">value {fmt(info.value)}</span>{' '}
        <span className="num">bias {fmt(info.bias)}</span>
      </p>
      {info.incoming.length > 0 && (
        <p className="num">In: {info.incoming.map((e) => `${e.from}→ ${e.weight.toFixed(2)}`).join(' · ')}</p>
      )}
      {info.outgoing.length > 0 && (
        <p className="num">Out: {info.outgoing.map((e) => `→${e.to} ${e.weight.toFixed(2)}`).join(' · ')}</p>
      )}
    </div>
  );
}

/** The live network graph (PLAN 2.5): weights, gradients or camera activations. */
export function NetworkSection({ index }: { index: number }) {
  const snapshot = useTraining((s) => s.snapshot);
  const state = useTraining((s) => s.state);
  const lastEpoch = useTraining((s) => s.lastEpoch);
  const active = useModels((s) => s.active);
  const classes = useDataset((s) => s.classes);
  const [mode, setMode] = useState<GraphMode>('weights');
  const [topK, setTopK] = useState(300);
  const [expandInput, setExpandInput] = useState(false);
  const [hover, setHover] = useState<NodeInfo | null>(null);
  const [outputRow, setOutputRow] = useState<number | null>(null);
  const [liveActs, setLiveActs] = useState<Float32Array[] | null>(null);
  const [renderMs, setRenderMs] = useState<number | null>(null);
  const graph = useRef<NetworkGraphHandle>(null);
  const camera = useCamera();

  const label = useMemo(() => {
    const map = new Map(classes.map((c) => [c.id, c.label]));
    return (id: string) => map.get(id) ?? id.replace(/^custom:/, '');
  }, [classes]);

  // The model being trained, else the active saved model.
  const trainingClasses = state?.classes;
  const labels = useMemo(() => {
    const ids = snapshot && trainingClasses ? trainingClasses : (active?.classes ?? []);
    return ids.map(label);
  }, [snapshot, trainingClasses, active, label]);
  const base: NetworkData | null = useMemo(() => {
    if (snapshot) return dataFromSnapshot(snapshot, labels);
    if (active) return dataFromModel(active.model, labels);
    return null;
  }, [snapshot, active, labels]);

  // A main-thread copy of the weights for live inference.
  const arch = state?.arch;
  const liveModel = useMemo(() => {
    if (snapshot && arch) {
      const m = new Sequential(arch, 0);
      loadSnapshotInto(m, snapshot);
      return m;
    }
    return active?.model.clone() ?? null;
  }, [snapshot, arch, active]);

  useEffect(() => {
    if (mode !== 'live' || !liveModel) return;
    return liveHand.subscribe((s) => {
      if (!s.vector) return;
      setLiveActs(liveActivations(liveModel, s.vector));
    });
  }, [mode, liveModel]);

  // One forward-pass pulse per finished epoch (skipped under reduced motion by the renderer).
  useEffect(() => {
    if (lastEpoch) graph.current?.pulse();
  }, [lastEpoch]);

  useEffect(() => {
    const id = setInterval(() => setRenderMs(graph.current?.lastRenderMs ?? null), 500);
    return () => clearInterval(id);
  }, []);

  const data = useMemo(() => {
    if (!base) return null;
    if (mode === 'live' && liveActs) return { ...base, activations: liveActs };
    return base;
  }, [base, mode, liveActs]);

  const k = lastEpoch?.numClasses ?? 0;
  const row =
    outputRow !== null && lastEpoch && outputRow < k
      ? Array.from(lastEpoch.confusion.subarray(outputRow * k, (outputRow + 1) * k))
      : null;

  return (
    <Section index={index} label="network">
      <div className={styles.controls}>
        <SelectField label="Show" value={mode} options={MODES} onChange={setMode} />
        <label className={styles.slider}>
          <span>
            Edges <span className="num">{topK}</span>
          </span>
          <input
            type="range"
            min={50}
            max={3000}
            step={50}
            value={topK}
            onChange={(e) => setTopK(e.currentTarget.valueAsNumber)}
          />
        </label>
        <CheckField label="All 63 inputs" checked={expandInput} onChange={setExpandInput} />
      </div>
      {mode === 'live' && (
        <div className={styles.camera}>
          <CameraPanel camera={camera} />
        </div>
      )}
      {data ? (
        <>
          <NetworkGraph
            ref={graph}
            data={data}
            mode={mode}
            topK={topK}
            expandInput={expandInput}
            height={460}
            onHover={setHover}
            onOutputClick={setOutputRow}
          />
          <p className={`num ${styles.meta}`} data-testid="graph-render-ms">
            {renderMs === null ? '' : `frame ${renderMs.toFixed(2)} ms`}
          </p>
          <NodeDetails info={hover} />
          {outputRow !== null && (
            <div className={styles.details}>
              <p>
                Predictions for true <strong>{labels[outputRow] ?? outputRow}</strong>
                {row ? ':' : ' appear after the first epoch.'}
              </p>
              {row && (
                <p className="num">
                  {row
                    .map((n, j) => ({ n, j }))
                    .filter((x) => x.n > 0)
                    .sort((a, b) => b.n - a.n)
                    .map((x) => `${labels[x.j] ?? x.j} ${x.n}`)
                    .join(' · ')}
                </p>
              )}
            </div>
          )}
        </>
      ) : (
        <p className={styles.note}>Load samples or save a model to see the network.</p>
      )}
    </Section>
  );
}
