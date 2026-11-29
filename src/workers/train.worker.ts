/// <reference lib="webworker" />
import { TrainController } from './controller';
import { TrainLoop } from './loop';
import { transferablesOf, type UiToWorker, type WorkerToUi } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

function post(msg: WorkerToUi): void {
  self.postMessage(msg, transferablesOf(msg));
}

const ctl = new TrainController(post);
const loop = new TrainLoop(
  ctl,
  post,
  (fn) => setTimeout(fn, 0),
  () => performance.now(),
);

self.onmessage = (event: MessageEvent<UiToWorker>) => {
  const msg = event.data;
  try {
    switch (msg.type) {
      case 'init':
        loop.pause();
        ctl.init(msg.arch, msg.seed, msg.classes);
        loop.flush();
        break;
      case 'loadModel':
        loop.pause();
        ctl.loadModel(msg.json);
        loop.flush();
        break;
      case 'setData':
        loop.pause();
        ctl.setData(msg.X, msg.y, msg.sessionIds);
        break;
      case 'configure':
        loop.pause();
        ctl.configure(msg.config);
        break;
      case 'start':
        loop.start();
        break;
      case 'pause':
        loop.pause();
        break;
      case 'step':
        loop.stepOnce();
        break;
      case 'reset':
        loop.pause();
        ctl.reset();
        loop.flush();
        break;
      case 'exportModel':
        post({ type: 'model', json: ctl.exportModel() });
        break;
    }
  } catch (e) {
    post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
  }
};
