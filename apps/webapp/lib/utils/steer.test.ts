import { describe, expect, it } from 'vitest';
import { removeRepeatedFeatures } from './steer';

const feature = (index: number, strength: number, layer = '6-res-jb') => ({
  modelId: 'gpt2-small',
  layer,
  index,
  strength,
});

describe('removeRepeatedFeatures', () => {
  it('keeps one copy of a feature repeated at the same strength', () => {
    expect(removeRepeatedFeatures([feature(1, 10), feature(2, 5), feature(1, 10)])).toEqual({
      features: [feature(1, 10), feature(2, 5)],
      conflict: null,
    });
  });

  it('reports the same feature at another strength', () => {
    expect(removeRepeatedFeatures([feature(1, 10), feature(2, 5), feature(1, 20)]).conflict).toEqual(feature(1, 20));
  });

  it('treats features on other layers or models as different', () => {
    const otherModel = { ...feature(1, 20), modelId: 'gemma-2-2b' };
    const features = [feature(1, 10), feature(1, 20, '7-res-jb'), otherModel];
    expect(removeRepeatedFeatures(features)).toEqual({ features, conflict: null });
  });

  it('keeps the other fields of the first copy', () => {
    const first = { ...feature(1, 10), explanation: 'first' };
    const repeat = { ...feature(1, 10), explanation: 'repeat' };
    expect(removeRepeatedFeatures([first, repeat]).features).toEqual([first]);
  });
});
