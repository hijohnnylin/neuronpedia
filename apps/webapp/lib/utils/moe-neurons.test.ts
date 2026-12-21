import {
  expertUnitOf,
  loopPositionLabel,
  loopPositionOf,
  moeExpertsFromMeta,
  NeuronDashboardMeta,
} from '@/lib/utils/moe-neurons';
import { describe, expect, it } from 'vitest';

// Layers 0-1 before the loop, physical 2-3 run three times (visits 2-7), physical 4 after it.
const visits: Record<string, [number, number]> = {
  '0': [0, 0],
  '1': [1, 0],
  '2': [2, 0],
  '3': [3, 0],
  '4': [2, 1],
  '5': [3, 1],
  '6': [2, 2],
  '7': [3, 2],
  '8': [4, 0],
};
const meta: NeuronDashboardMeta = {
  neuron_source: {
    source: 'moe_experts',
    n_experts: 4,
    d_ff: 10,
    loop: { core_start: 2, core_end: 4, num_passes: 3, visits },
  },
};

describe('moeExpertsFromMeta', () => {
  it('reads experts and width', () => {
    expect(moeExpertsFromMeta(meta)).toEqual({ numExperts: 4, expertWidth: 10 });
  });
  it('is null for dense neurons and missing meta', () => {
    expect(moeExpertsFromMeta({ neuron_source: { source: 'mlp' } })).toBeNull();
    expect(moeExpertsFromMeta({})).toBeNull();
    expect(moeExpertsFromMeta(null)).toBeNull();
  });
});

describe('expertUnitOf', () => {
  const experts = { numExperts: 4, expertWidth: 10 };
  it('splits the index', () => {
    expect(expertUnitOf(0, experts)).toEqual({ expert: 0, unit: 0 });
    expect(expertUnitOf(23, experts)).toEqual({ expert: 2, unit: 3 });
    expect(expertUnitOf(39, experts)).toEqual({ expert: 3, unit: 9 });
  });
  it('is null outside the experts', () => {
    expect(expertUnitOf(40, experts)).toBeNull();
    expect(expertUnitOf(-1, experts)).toBeNull();
  });
});

describe('loopPositionOf', () => {
  it('links passes of the same physical layer', () => {
    expect(loopPositionOf(meta, 2)).toMatchObject({ physicalLayer: 2, pass: 0, prevLayer: null, nextLayer: 4 });
    expect(loopPositionOf(meta, 4)).toMatchObject({ physicalLayer: 2, pass: 1, prevLayer: 2, nextLayer: 6 });
    expect(loopPositionOf(meta, 7)).toMatchObject({ physicalLayer: 3, pass: 2, prevLayer: 5, nextLayer: null });
  });
  it('has no neighbours outside the loop', () => {
    expect(loopPositionOf(meta, 1)).toMatchObject({ inLoop: false, numPasses: 1, prevLayer: null, nextLayer: null });
    expect(loopPositionOf(meta, 8)).toMatchObject({ physicalLayer: 4, inLoop: false });
  });
  it('is null without a loop or for an unknown layer', () => {
    expect(loopPositionOf({ neuron_source: { source: 'moe_experts' } }, 2)).toBeNull();
    expect(loopPositionOf(meta, 99)).toBeNull();
  });
  it('labels the position', () => {
    expect(loopPositionLabel(loopPositionOf(meta, 4)!)).toBe('Physical layer 2, pass 2 of 3');
    expect(loopPositionLabel(loopPositionOf(meta, 0)!)).toBe('Physical layer 0, outside the loop');
  });
});
