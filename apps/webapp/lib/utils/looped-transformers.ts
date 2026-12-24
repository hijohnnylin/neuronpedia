import { loopPositionOf, NeuronDashboardLoop } from '@/lib/utils/moe-neurons';

export const LOOPED_TRANSFORMERS_RELEASE = 'looped-transformers';
export const INKLING_MODEL_ID = 'inkling-2-mini';

// The release's Jump To starts on this neuron, which responds to food and recipes on every pass.
export const LOOPED_TRANSFORMERS_JUMP_TO = { layer: '36', index: '11096' };

// The index a Jump to Feature box starts on: the neuron above when the box starts on its layer, else 0.
export function getJumpToFeatureIndex(modelId: string, source: string) {
  return modelId === INKLING_MODEL_ID && source === LOOPED_TRANSFORMERS_JUMP_TO.layer
    ? LOOPED_TRANSFORMERS_JUMP_TO.index
    : '0';
}

// The release's Browse opens here. The first layers have no explanations yet.
export const LOOPED_TRANSFORMERS_START_LAYER = '24';

const STORED_LAYERS = 24;
const CORE_START = 6;
const CORE_END = 18;
const NUM_PASSES = 3;

type LoopVisit = { layer: number; physicalLayer: number; pass: number };

function range(from: number, to: number) {
  return Array.from({ length: to - from }, (_, i) => from + i);
}

function numberVisits(): LoopVisit[] {
  return [
    ...range(0, CORE_START).map((physicalLayer) => ({ physicalLayer, pass: 0 })),
    ...range(0, NUM_PASSES).flatMap((pass) =>
      range(CORE_START, CORE_END).map((physicalLayer) => ({ physicalLayer, pass })),
    ),
    ...range(CORE_END, STORED_LAYERS).map((physicalLayer) => ({ physicalLayer, pass: 0 })),
  ].map((visit, layer) => ({ layer, ...visit }));
}

const visits = numberVisits();

// Inkling 2 Mini's loop, in the form its dashboard export's meta.json has it, so pages can use it
// without loading that file.
export const INKLING_LOOP: NeuronDashboardLoop = {
  core_start: CORE_START,
  core_end: CORE_END,
  num_passes: NUM_PASSES,
  visits: Object.fromEntries(visits.map((v) => [String(v.layer), [v.physicalLayer, v.pass]])),
};

// Neuronpedia's layers of Inkling 2 Mini, by where they are: before the loop, each pass, after it.
export const INKLING_LAYERS = {
  before: visits.filter((v) => v.physicalLayer < CORE_START).map((v) => v.layer),
  passes: range(0, NUM_PASSES).map((pass) =>
    visits
      .filter((v) => v.pass === pass && v.physicalLayer >= CORE_START && v.physicalLayer < CORE_END)
      .map((v) => v.layer),
  ),
  after: visits.filter((v) => v.physicalLayer >= CORE_END).map((v) => v.layer),
};

export function inklingLoopPosition(layer: number) {
  return loopPositionOf({ neuron_source: { loop: INKLING_LOOP } }, layer);
}

// eg "Inkling 2 Mini · Neurons, Layer 24 (loop 2 of 3)"
export function getLoopedNeuronLayerTitle(modelName: string, layer: string) {
  const position = inklingLoopPosition(Number(layer));
  const title = `${modelName} · Neurons, Layer ${layer}`;
  if (!position) {
    return title;
  }
  return `${title} (${position.inLoop ? `loop ${position.pass + 1} of ${position.numPasses}` : 'outside the loop'})`;
}
