import type { ActivationName } from '../../engine';
import { NetworkGraph } from '../../viz/NetworkGraph';
import { StaticHand } from '../../viz/StaticHand';
import { fmt, fmtPct, fmtTerm } from './format';
import type { ExplainView, NeuronView } from './view';
import styles from './Explain.module.css';

/** Losses get more digits, so small changes stay visible. */
const LOSS_DIGITS = 6;

const ACTIVATION_FORMULA: Record<ActivationName, string> = {
  linear: 'z (linear, the logit)',
  relu: 'max(0, z)',
  leakyRelu: 'max(0.01 z, z)',
  tanh: 'tanh(z)',
  sigmoid: '1 / (1 + e^−z)',
};

const ACTIVATION_NAME: Record<ActivationName, string> = {
  linear: 'linear',
  relu: 'ReLU',
  leakyRelu: 'leaky ReLU',
  tanh: 'tanh',
  sigmoid: 'sigmoid',
};

export function neuronName(n: Pick<NeuronView, 'layer' | 'neuron'>): string {
  return `layer ${n.layer + 1}, unit ${n.neuron}`;
}

function Stat({ label, value, testId }: { label: string; value: string; testId?: string }) {
  return (
    <div className={styles.stat}>
      <span className={styles.statLabel}>{label}</span>
      <span className={styles.statValue} data-testid={testId}>
        {value}
      </span>
    </div>
  );
}

export function InputStep({ view }: { view: ExplainView }) {
  return (
    <>
      <p className={styles.lead}>
        The network sees 63 numbers: 21 hand landmarks with x, y and z each, centred on the wrist. Each dot in
        the drawing is one row of the table. Larger dots are nearer to the camera.
      </p>
      <div className={styles.split}>
        <div className={styles.hand}>
          <StaticHand
            vector={view.input.features}
            numbered
            ariaLabel="The input hand: 21 numbered landmarks drawn from the 63 numbers in the table."
          />
        </div>
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <caption>Input features, 21 landmarks × (x, y, z)</caption>
            <thead>
              <tr>
                <th scope="col">Landmark</th>
                <th scope="col">x</th>
                <th scope="col">y</th>
                <th scope="col">z</th>
              </tr>
            </thead>
            <tbody>
              {view.input.landmarks.map((r) => (
                <tr key={r.index}>
                  <td className={styles.text}>
                    <span className="num">{r.index}</span> {r.name}
                  </td>
                  <td>{fmt(r.x)}</td>
                  <td>{fmt(r.y)}</td>
                  <td>{fmt(r.z)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

export function LayerStep({ view }: { view: ExplainView }) {
  const n = view.neuron;
  const output = n.activation === 'linear';
  return (
    <>
      <p className={styles.lead}>
        Each unit multiplies every input by a weight, adds them up with a bias, then applies its activation.
        This is {neuronName(n)} of {n.units}. Change the layer or unit on the right. The table lists the{' '}
        {n.terms.length} largest of {n.inputs} terms.
      </p>
      <p className={styles.formula}>z = Σ wᵢ · xᵢ + b</p>
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <caption>Terms of z for {neuronName(n)}, largest first</caption>
          <thead>
            <tr>
              <th scope="col">Input</th>
              <th scope="col">wᵢ</th>
              <th scope="col">xᵢ</th>
              <th scope="col">wᵢ · xᵢ</th>
            </tr>
          </thead>
          <tbody>
            {n.terms.map((t) => (
              <tr key={t.index}>
                <td className={styles.text}>{t.label}</td>
                <td>{fmt(t.w)}</td>
                <td>{fmt(t.x)}</td>
                <td>{fmtTerm(t.product)}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            {n.restCount > 0 && (
              <tr>
                <td className={styles.text} colSpan={3}>
                  {n.restCount} more terms
                </td>
                <td>{fmtTerm(n.restValue)}</td>
              </tr>
            )}
            <tr>
              <td className={styles.text} colSpan={3}>
                Bias b
              </td>
              <td>{fmtTerm(n.bias)}</td>
            </tr>
            <tr className={styles.total}>
              <td className={styles.text} colSpan={3}>
                z
              </td>
              <td data-testid="neuron-z">{fmt(n.z)}</td>
            </tr>
          </tfoot>
        </table>
      </div>
      <p className={styles.formula}>
        a = {ACTIVATION_NAME[n.activation]}(z) = {ACTIVATION_FORMULA[n.activation]} ={' '}
        <span data-testid="neuron-a">{fmt(n.a)}</span>
      </p>
      {output && (
        <p className={styles.note}>
          This is the output layer. Its activations are the logits, which softmax turns into probabilities in
          the next step.
        </p>
      )}
    </>
  );
}

export function SoftmaxStep({ view }: { view: ExplainView }) {
  const rows = view.softmax.rows;
  return (
    <>
      <p className={styles.lead}>
        Softmax turns the output layer&apos;s logits into probabilities that add up to 1. The largest logit
        becomes the prediction: {view.softmax.predictedLabel}.
      </p>
      <p className={styles.formula}>pₖ = e^zₖ / Σⱼ e^zⱼ</p>
      <ul className={styles.bars} aria-label="Probability per class, highest first">
        {rows.map((r) => (
          <li key={r.index} className={`${styles.bar} ${r.predicted ? styles.barAccent : ''}`}>
            <span>
              {r.label}
              {r.isTrue ? ' (true)' : ''}
              {r.predicted ? ' (predicted)' : ''}
            </span>
            <span className={styles.track} aria-hidden="true">
              <span className={styles.fill} style={{ width: `${Math.max(0, Math.min(1, r.p)) * 100}%` }} />
            </span>
            <span className={`num ${styles.barNum}`}>{fmtPct(r.p)}</span>
            <span className={`num ${styles.barNum}`} title="logit">
              z {fmt(r.logit, 3)}
            </span>
          </li>
        ))}
      </ul>
    </>
  );
}

export function LossStep({ view }: { view: ExplainView }) {
  const { trueLabel, pTrue, loss } = view.loss;
  const wrong = view.softmax.predicted !== view.loss.trueIndex;
  return (
    <>
      <p className={styles.lead}>
        The loss measures how surprised the network is by the true class. It only looks at the probability of
        the true class: the lower that probability, the higher the loss.
      </p>
      <p className={styles.formula}>
        L = −log p(true) = −log p({trueLabel}) = −log {fmt(pTrue, LOSS_DIGITS)}
      </p>
      <div className={styles.result}>
        <Stat label={`p(${trueLabel})`} value={fmtPct(pTrue)} />
        <Stat label="Loss" value={fmt(loss, LOSS_DIGITS)} testId="loss-value" />
      </div>
      <p className={styles.note}>
        {wrong
          ? `The network predicted ${view.softmax.predictedLabel}, not ${trueLabel}, so the loss is high.`
          : `The network predicted ${trueLabel} correctly.`}
      </p>
    </>
  );
}

export function BackwardStep({ view }: { view: ExplainView }) {
  const b = view.backward;
  return (
    <>
      <p className={styles.lead}>
        Backpropagation asks how the loss changes with each value. At the output it is simply the predicted
        probability minus the target: dL/dz = p − y. Each layer then passes its gradient back through its
        weights, dL/da = W · dL/dz, and through its activation, dL/dz = dL/da · f′(z).
      </p>
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <caption>Output gradient, largest |dL/dz| first</caption>
          <thead>
            <tr>
              <th scope="col">Class</th>
              <th scope="col">p</th>
              <th scope="col">y</th>
              <th scope="col">dL/dz = p − y</th>
            </tr>
          </thead>
          <tbody>
            {b.output.map((r) => (
              <tr key={r.index}>
                <td className={styles.text}>{r.label}</td>
                <td>{fmt(r.p)}</td>
                <td>{r.y}</td>
                <td>{fmt(r.dLdz)}</td>
              </tr>
            ))}
          </tbody>
          {b.outputRest > 0 && (
            <tfoot>
              <tr>
                <td className={styles.text} colSpan={4}>
                  {b.outputRest} more classes with smaller gradients
                </td>
              </tr>
            </tfoot>
          )}
        </table>
      </div>
      <ul className={styles.layerGrads} aria-label="Gradient per layer, from the output back to the input">
        {b.layers.map((l) => (
          <li key={l.layer}>
            <p>
              <strong>Layer {l.layer + 1}</strong> · {l.units} units · {ACTIVATION_NAME[l.activation]}
            </p>
            {l.selected && (
              <p className="num" data-testid="selected-dldz">
                unit {l.selected.unit}: dL/da {fmt(l.selected.dLda)} · dL/dz {fmt(l.selected.dLdz)}
              </p>
            )}
            <p className="num">
              Largest dL/dz: {l.top.map((u) => `unit ${u.unit} ${fmt(u.dLdz)}`).join(' · ')}
            </p>
          </li>
        ))}
      </ul>
      <p className={styles.note}>
        Edges are drawn by |dL/dW| = |x · dL/dz|. Ink edges have a positive gradient, red edges a negative
        one.
      </p>
      <NetworkGraph data={b.graph} mode="gradients" topK={300} height={380} motion={false} />
    </>
  );
}

export function UpdateStep({ view }: { view: ExplainView }) {
  const u = view.update;
  const n = view.neuron;
  return (
    <>
      <p className={styles.lead}>
        Gradient descent moves every weight a small step against its gradient: ΔW = −lr · dL/dW. The table
        shows the incoming weights of {neuronName(n)} with the largest terms. All weights in all layers change
        the same way.
      </p>
      <p className={styles.formula}>ΔW = −{u.lr} · dL/dW</p>
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <caption>Weight update for {neuronName(n)}</caption>
          <thead>
            <tr>
              <th scope="col">Input</th>
              <th scope="col">w before</th>
              <th scope="col">dL/dw</th>
              <th scope="col">Δw</th>
              <th scope="col">w after</th>
            </tr>
          </thead>
          <tbody>
            {u.weights.map((w) => (
              <tr key={w.index}>
                <td className={styles.text}>{w.label}</td>
                <td>{fmt(w.before)}</td>
                <td>{fmt(w.grad)}</td>
                <td>{fmtTerm(w.delta, 6)}</td>
                <td>{fmt(w.after)}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <td className={styles.text}>Bias b</td>
              <td>{fmt(u.bias.before)}</td>
              <td>{fmt(u.bias.grad)}</td>
              <td>{fmtTerm(u.bias.delta, 6)}</td>
              <td>{fmt(u.bias.after)}</td>
            </tr>
          </tfoot>
        </table>
      </div>
      <p className={styles.lead}>Then the same sample goes through the updated network again.</p>
      <div className={styles.result}>
        <Stat label="Loss before" value={fmt(u.lossBefore, LOSS_DIGITS)} testId="loss-before" />
        <Stat label="New loss" value={fmt(u.lossAfter, LOSS_DIGITS)} testId="loss-after" />
        <Stat label="Change" value={fmt(u.lossChange, LOSS_DIGITS)} testId="loss-change" />
      </div>
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <caption>Before and after one step</caption>
          <thead>
            <tr>
              <th scope="col">Value</th>
              <th scope="col">Before</th>
              <th scope="col">After</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td className={styles.text}>p({view.loss.trueLabel})</td>
              <td>{fmtPct(u.pTrueBefore)}</td>
              <td>{fmtPct(u.pTrueAfter)}</td>
            </tr>
            <tr>
              <td className={styles.text}>z of {neuronName(n)}</td>
              <td>{fmt(u.zBefore)}</td>
              <td>{fmt(u.zAfter)}</td>
            </tr>
            <tr>
              <td className={styles.text}>Prediction</td>
              <td>{view.softmax.predictedLabel}</td>
              <td>{u.predictedAfterLabel}</td>
            </tr>
          </tbody>
        </table>
      </div>
      {u.lossChange >= 0 && (
        <p className={styles.note}>
          The loss did not go down. The learning rate is too large for this sample, or the gradient is too
          small to change the float32 weights. Try a smaller or larger learning rate.
        </p>
      )}
    </>
  );
}
