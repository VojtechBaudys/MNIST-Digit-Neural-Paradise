/**
 * Public API of the from-scratch neural-network engine. Pure TypeScript, no dependencies, no DOM:
 * it runs in the browser, in workers and in Node.
 */
export { Rng, mulberry32, deriveSeed, gaussian, shuffleInPlace, type MutableArrayLike } from './rng';
export {
  type Mat,
  mat,
  zeros,
  fromRows,
  clone,
  get,
  set,
  matmul,
  addRowVec,
  colSum,
  add,
  sub,
  mul,
  scale,
  map,
  argmaxRow,
  row,
} from './tensor';
export {
  type Activation,
  type ActivationName,
  ACTIVATION_NAMES,
  LEAKY_SLOPE,
  getActivation,
  isActivationName,
} from './activations';
export { Dense, defaultInit, type DenseOptions, type InitName } from './layers';
export { softmaxRows, softmaxCrossEntropy } from './losses';
export {
  type LrSchedule,
  type OptimizerConfig,
  type OptimizerType,
  Optimizer,
  SGD,
  Momentum,
  Adam,
  createOptimizer,
  defaultOptimizerConfig,
  scheduledLr,
} from './optimizers';
export {
  type Arch,
  type LayerSpec,
  type Param,
  Sequential,
  DEFAULT_ARCH,
  EVAL_CHUNK,
  defaultArch,
  createDefaultModel,
  forEachChunk,
} from './model';
export {
  type BatchInfo,
  type Dataset,
  type EarlyStoppingConfig,
  type EpochInfo,
  type EvalResult,
  type Monitor,
  type StepResult,
  type StopReason,
  type TrainCallbacks,
  type TrainConfig,
  type TrainResult,
  type TrainSessionOptions,
  TrainSession,
  defaultTrainConfig,
  evaluate,
  train,
} from './trainer';
export {
  type ConfusionMatrix,
  type Histogram,
  type PerClassMetrics,
  accuracy,
  argmaxRows,
  confusionMatrix,
  perClassMetrics,
  histogram,
  weightHistograms,
  l2Norm,
  gradientNorms,
} from './metrics';
export {
  type ForwardLayerValues,
  type LayerTrace,
  type SampleTrace,
  type UpdatePreview,
  traceSample,
} from './trace';
export {
  type JsonValue,
  type LoadedModel,
  type ModelJson,
  type ModelMeta,
  MODEL_FORMAT,
  serializeModel,
  deserializeModel,
  encodeBase64,
  decodeBase64,
  float32ToBase64,
  base64ToFloat32,
} from './serialize';
export { type LabeledData, makeSpiral, makeXor } from './toy-data';
