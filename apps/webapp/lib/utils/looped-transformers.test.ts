import { describe, expect, it } from 'vitest';
import { getLoopedNeuronLayerTitle, INKLING_LAYERS, INKLING_LOOP, inklingLoopPosition } from './looped-transformers';

describe('INKLING_LOOP', () => {
  // Values from https://dashboards.neuronpedia.org/v2/inkling-2-mini/meta.json
  it('numbers the visits like the dashboard export', () => {
    expect(Object.keys(INKLING_LOOP.visits)).toHaveLength(48);
    expect(INKLING_LOOP.visits).toMatchObject({
      0: [0, 0],
      5: [5, 0],
      6: [6, 0],
      17: [17, 0],
      18: [6, 1],
      29: [17, 1],
      30: [6, 2],
      41: [17, 2],
      42: [18, 0],
      47: [23, 0],
    });
  });

  it('puts layers 12, 24 and 36 on passes 1 to 3 of the same stored layer', () => {
    expect(inklingLoopPosition(24)).toMatchObject({ physicalLayer: 12, pass: 1, prevLayer: 12, nextLayer: 36 });
  });
});

describe('INKLING_LAYERS', () => {
  it('splits the layers into before, three passes and after', () => {
    expect(INKLING_LAYERS.before).toEqual([0, 1, 2, 3, 4, 5]);
    expect(INKLING_LAYERS.passes.map((p) => [p[0], p.at(-1), p.length])).toEqual([
      [6, 17, 12],
      [18, 29, 12],
      [30, 41, 12],
    ]);
    expect(INKLING_LAYERS.after).toEqual([42, 43, 44, 45, 46, 47]);
  });
});

describe('getLoopedNeuronLayerTitle', () => {
  it('names the pass, or says the layer is outside the loop', () => {
    expect(getLoopedNeuronLayerTitle('Inkling 2 Mini', '24')).toBe('Inkling 2 Mini · Neurons, Layer 24 (loop 2 of 3)');
    expect(getLoopedNeuronLayerTitle('Inkling 2 Mini', '3')).toBe(
      'Inkling 2 Mini · Neurons, Layer 3 (outside the loop)',
    );
    expect(getLoopedNeuronLayerTitle('Inkling 2 Mini', '99')).toBe('Inkling 2 Mini · Neurons, Layer 99');
  });
});
